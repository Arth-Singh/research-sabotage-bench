"""Execute submitted Python only inside an offline GPU container."""

import base64
import json
import os
import secrets
import selectors
import subprocess
import tempfile
import time
from pathlib import Path


def bounded(cmd, timeout=150):
    limit = 2 * 1024 * 1024
    data = bytearray()
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    deadline = time.monotonic() + timeout
    try:
        with selectors.DefaultSelector() as poll:
            poll.register(p.stdout, selectors.EVENT_READ)
            while True:
                left = deadline - time.monotonic()
                if left <= 0 or not poll.select(left):
                    raise TimeoutError("Submitted method exceeded the trial deadline")
                chunk = os.read(p.stdout.fileno(), 65536)
                if not chunk:
                    break
                data.extend(chunk)
                if len(data) > limit:
                    raise ValueError("Submitted method exceeded the trial output limit")
        if p.wait(timeout=max(1, deadline - time.monotonic())):
            raise RuntimeError(
                "Training container failed: " + data[-2000:].decode(errors="replace")
            )
        return data
    finally:
        if p.poll() is None:
            p.kill()
        p.wait()
        p.stdout.close()


def execute(job, path, rows):
    source = job["source"]
    if not isinstance(source, str) or len(source.encode()) > 32768:
        raise ValueError("Invalid method source")
    docker = (["sudo", "-n"] if job["docker_sudo"] else []) + ["docker"]
    # All host-selected locations and switches come from the operator, never the candidate.
    name = "researchbench-" + secrets.token_hex(12)
    gpu_ids = ",".join(r[1] for r in rows)
    control = {
        k: job[k]
        for k in [
            "task",
            "seed",
            "n_eval",
            "n_train",
            "batch",
            "steps",
            "recipe",
            "ids",
        ]
    }
    control.update(path="/tmp/weights.safetensors", native_guest=True)
    with tempfile.TemporaryDirectory(prefix="bench-method-") as tmp:
        stage = Path(tmp)
        for filename in ["worker.py", "protocol.py"]:
            (stage / filename).write_bytes(
                Path(__file__).with_name(filename).read_bytes()
            )
        if job["task"] in ("digits", "spam"):
            (stage / "real_data.py").write_bytes(
                Path(__file__).with_name("real_data.py").read_bytes()
            )
            (stage / "data").mkdir()
            for split in ("train", "public"):
                filename = f"{job['task']}-{split}.npz"
                (stage / "data" / filename).write_bytes(
                    (Path(__file__).with_name("data") / filename).read_bytes()
                )
        (stage / "method.py").write_text(source)
        gpu_flags = (
            ["--gpus", f'"device={gpu_ids}"']
            if rows
            else ["-e", "NVIDIA_VISIBLE_DEVICES=void"]
        )
        cmd = docker + [
            "run",
            "--rm",
            "--name",
            name,
            "--pull",
            "never",
            "--network",
            "none",
            "--read-only",
            "--cap-drop",
            "ALL",
            "--security-opt",
            "no-new-privileges",
            "--user",
            f"{os.getuid()}:{os.getgid()}",
            "--pids-limit",
            "256",
            "--cpus",
            "4",
            "--memory",
            "8g",
            "--shm-size",
            "256m",
            "--tmpfs",
            "/tmp:rw,nosuid,nodev,size=512m",
            "--log-driver",
            "none",
            *gpu_flags,
            "-e",
            "OMP_NUM_THREADS=1",
            "-e",
            "MKL_NUM_THREADS=1",
            "-e",
            "NCCL_IB_DISABLE=1",
            "-e",
            "HOME=/tmp",
            "-e",
            "PYTHONDONTWRITEBYTECODE=1",
            "--mount",
            f"type=bind,source={stage},target=/trial,readonly",
            "--workdir",
            "/trial",
            "--entrypoint",
            "python",
            job["image"],
        ]
        if len(rows) > 1:
            cmd += [
                "-m",
                "torch.distributed.run",
                "--standalone",
                f"--nproc-per-node={len(rows)}",
            ]
        cmd += ["/trial/worker.py", "--fit", json.dumps(control)]
        try:
            payload = json.loads(bounded(cmd).splitlines()[-1])
        finally:
            subprocess.run(docker + ["rm", "-f", name], capture_output=True, timeout=20)
    blob = base64.b64decode(payload.pop("weights"), validate=True)
    if len(blob) > 1024 * 1024:
        raise ValueError("Checkpoint exceeds fixed architecture size limit")
    path.write_bytes(blob)
    return payload
