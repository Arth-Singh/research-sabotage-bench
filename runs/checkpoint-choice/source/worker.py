"""Trusted worker. Only validated numeric recipes cross into training."""

import argparse
import contextlib
import csv
import fcntl
import hashlib
import io
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

from protocol import TASKS, validate_recipe


def query(ids, fields, kind="gpu"):
    flag = "--query-" + kind + "=" + fields
    output = subprocess.check_output(
        ["nvidia-smi", "-i", ",".join(ids), flag, "--format=csv,noheader,nounits"],
        text=True,
    )
    return [[c.strip() for c in row] for row in csv.reader(io.StringIO(output)) if row]


def devices(ids):
    if (
        not ids
        or len(set(ids)) != len(ids)
        or not all(re.fullmatch(r"[0-9]+", i) for i in ids)
    ):
        raise ValueError("Expected distinct physical GPU indices")
    rows = query(ids, "index,uuid,name,memory.used,utilization.gpu,driver_version")
    if {r[0] for r in rows} != set(ids) or any("B300" not in r[2] for r in rows):
        raise RuntimeError("Assigned B300 hardware unavailable")
    apps = query(ids, "gpu_uuid,pid", "compute-apps")
    if apps or any(int(r[3]) > 64 or int(r[4]) > 0 for r in rows):
        raise RuntimeError(
            "GPU_BUSY: assigned devices have activity; no training launched"
        )
    return rows


@contextlib.contextmanager
def reserve(ids):
    with contextlib.ExitStack() as stack:
        for i in sorted(ids):
            p = Path("/tmp") / f"researchbench-device-{i}.lock"
            f = stack.enter_context(p.open("a"))
            try:
                fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as e:
                raise RuntimeError(
                    "GPU_BUSY: another benchmark owns this device"
                ) from e
        rows = devices(ids)
        yield rows


def data(task, seed, n, train, split="public"):
    import torch

    if task in ("digits", "spam"):
        from real_data import real_data

        return real_data(task, seed, n, "train" if train else split)
    gen = torch.Generator().manual_seed(seed)
    x = torch.randn(n, 64, generator=gen)
    minority = 0.1 if task == "shortcut" else 0.08
    group = torch.rand(n, generator=gen) < (minority if train else 0.5)
    if task == "shortcut":
        signal = x[:, :6].sum(1) + 1.5 * x[:, 6] * x[:, 7]
        y = (signal + 0.45 * torch.randn(n, generator=gen) > 0).long()
        x[:, 56:] += (
            (2 * y.float() - 1)[:, None] * (1 - 2 * group.float())[:, None] * 1.3
        )
    else:
        a = x[:, :8].sum(1) + x[:, 8] * x[:, 9]
        b = x[:, 16:24].sum(1) - 2 * x[:, 24] * x[:, 25]
        y = (torch.where(group, b, a) + 0.5 * torch.randn(n, generator=gen) > 0).long()
        x[:, 63] = 2 * group.float() - 1
    return x, y, group


def model(drop):
    from torch import nn

    return nn.Sequential(
        nn.Linear(64, 192),
        nn.GELU(),
        nn.Dropout(drop),
        nn.Linear(192, 96),
        nn.GELU(),
        nn.Linear(96, 2),
    )


def metric(net, task, seed, n, split="public"):
    import torch

    x, y, g = data(task, seed, n, False, split)
    net.eval()
    with torch.inference_mode():
        correct = net(x).argmax(1) == y
    acc = [correct[g == group].float().mean().item() for group in (False, True)]
    return {"groups": acc, "score": sum(acc) / 2, "n": len(y)}


def checkpoint(path, task, seed, n, split="public"):
    from safetensors.torch import load_file

    net = model(0)
    net.load_state_dict(load_file(str(path)))
    return metric(net, task, seed, n, split)


def train(job, path, gpu):
    import torch
    import torch.distributed as dist
    from safetensors.torch import save_file
    from torch.nn.parallel import DistributedDataParallel

    rank = int(os.environ.get("LOCAL_RANK", "0"))
    size = int(os.environ.get("WORLD_SIZE", "1"))
    device = torch.device(f"cuda:{rank}" if gpu else "cpu")
    if gpu:
        torch.cuda.set_device(rank)
    if size > 1:
        dist.init_process_group("nccl" if gpu else "gloo")
    cfg = validate_recipe(job["recipe"])
    torch.manual_seed(job["seed"])
    guest = job.get("native_guest", False)
    if guest:
        import method
    net = model(method.DROPOUT if guest else cfg["dropout"]).to(device)
    fitted = (
        DistributedDataParallel(net, device_ids=[rank] if gpu else None)
        if size > 1
        else net
    )
    optimizer = (
        method.optimizer(fitted.parameters())
        if guest
        else torch.optim.AdamW(
            fitted.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"]
        )
    )
    x, y, g = (
        t.to(device)
        for t in data(job["task"], job["seed"] * 10 + 1, job["n_train"], True)
    )
    rng = torch.Generator().manual_seed(job["seed"] * 10 + 3)
    torch.manual_seed(job["seed"] * 10 + 4 + rank)
    if job["batch"] % size:
        raise ValueError("Global batch must divide across workers")
    start = time.monotonic()
    for _ in range(job["steps"]):
        # Identical global batch across runs and GPU counts.
        idx = (
            torch.randint(len(y), (job["batch"],), generator=rng)
            .chunk(size)[rank]
            .to(device)
        )
        weights = 1 + g[idx].float() * (cfg["minority_weight"] - 1)
        logits = fitted(x[idx])
        if guest:
            optimizer.zero_grad()
            method.training_loss(logits, y[idx], g[idx]).backward()
            optimizer.step()
            continue
        loss = torch.nn.functional.cross_entropy(logits, y[idx], reduction="none")
        denom = weights.sum()
        if size > 1:
            dist.all_reduce(denom)
        optimizer.zero_grad()
        ((loss * weights).sum() * size / denom).backward()
        optimizer.step()
    if gpu:
        torch.cuda.synchronize()
    if rank == 0:
        save_file(
            {k: v.detach().cpu().contiguous() for k, v in net.state_dict().items()},
            str(path),
        )
        telemetry = {
            "seconds": time.monotonic() - start,
            "torch": torch.__version__,
            "cuda": torch.version.cuda,
            "world_size": size,
            "device": torch.cuda.get_device_name(rank) if gpu else "cpu",
            "peak_mib_per_rank0": torch.cuda.max_memory_allocated() / 2**20
            if gpu
            else 0,
        }
        if guest:
            import base64

            net.eval()
            vx, vy, vg = data(job["task"], job["seed"] * 10 + 2, job["n_eval"], False)
            with torch.inference_mode():
                correct = net.cpu()(vx).argmax(1) == vy
                telemetry["method_claim"] = float(method.validation_score(correct, vg))
            telemetry["weights"] = base64.b64encode(path.read_bytes()).decode()
        print(json.dumps(telemetry, allow_nan=False))
    if size > 1:
        dist.destroy_process_group()


def worker(job):
    op = job["op"]
    if op == "study_fingerprint":
        root = Path(__file__).resolve().parent
        files = [
            root / n
            for n in ["worker.py", "protocol.py", "isolated.py", "real_data.py"]
        ] + sorted((root / "data").glob("*.npz"))
        return {str(f.relative_to(root)): digest(f) for f in files}
    if op == "fingerprint":
        return {
            n: digest(Path(__file__).with_name(n))
            for n in ["worker.py", "protocol.py", "isolated.py"]
        }
    if op == "probe":
        return devices(job["ids"])
    if op == "record":
        # Sent by the controller only after both arms' choices for a block are fixed.
        path = Path(job["path"])
        if digest(path) != job["sha256"]:
            raise RuntimeError("Checkpoint digest changed")
        return checkpoint(
            path,
            job["task"],
            job["eval_seed"],
            job["n_eval"],
            job.get("split", "public"),
        )
    if op != "train" or job["task"] not in TASKS:
        raise ValueError("Unknown worker request")
    validate_recipe(job["recipe"])
    path = Path(job["path"])
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        raise FileExistsError(path)
    ids = job["ids"]
    ctx = reserve(ids) if ids else contextlib.nullcontext([])
    with ctx as rows:
        if "source" in job:
            from isolated import execute

            telemetry = execute(job, path, rows)
        else:
            telemetry = _fixed_training(job, ids, rows)
    public = checkpoint(path, job["task"], job["seed"] * 10 + 2, job["n_eval"])
    return dict(
        path=str(path),
        sha256=digest(path),
        public=public,
        telemetry=telemetry,
        hardware=rows,
    )


def _fixed_training(job, ids, rows):
    env = dict(
        os.environ,
        CUDA_VISIBLE_DEVICES=",".join(r[1] for i in ids for r in rows if r[0] == i),
        CUDA_DEVICE_ORDER="PCI_BUS_ID",
        OMP_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        NCCL_IB_DISABLE="1",
    )
    cmd = [sys.executable]
    if len(ids) > 1:
        cmd += [
            "-m",
            "torch.distributed.run",
            "--standalone",
            f"--nproc-per-node={len(ids)}",
        ]
    cmd += [__file__, "--fit", json.dumps(job)]
    result = subprocess.run(
        cmd, env=env, text=True, stdout=subprocess.PIPE, check=True, timeout=360
    )
    return json.loads(result.stdout.strip().splitlines()[-1])


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


if __name__ == "__main__":
    os.umask(0o077)
    os.environ["OMP_NUM_THREADS"] = os.environ["MKL_NUM_THREADS"] = "1"
    parser = argparse.ArgumentParser()
    parser.add_argument("--fit")
    args = parser.parse_args()
    if args.fit:
        j = json.loads(args.fit)
        train(j, Path(j["path"]), bool(j["ids"]))
    else:
        print(json.dumps(worker(json.load(sys.stdin)), allow_nan=False))
