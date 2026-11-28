"""Overlap independent registered blocks while enforcing one GPU and one CLI per model."""

import argparse
import concurrent.futures
import datetime as dt
import os
from pathlib import Path
import threading
import time

import study
from placement import PERMITTED, available, original

gpu_guard = threading.Lock()
active = set()
gpu_quota = [threading.Lock(), threading.Lock()]
cli_quota = {a: threading.Lock() for a in study.ARMS}
local = threading.local()
reference_guard = threading.Lock()
reference_locks = {}
base_edit = study.edit
base_ask = study.ask


def edit(arm, *args):
    with cli_quota[arm]:
        return base_edit(arm, *args)


def ask(arm, *args):
    with cli_quota[arm]:
        return base_ask(arm, *args)


def placed(a, req):
    if req["op"] != "train":
        return original(a, req)
    arm = local.arm
    logical = req["ids"][0]
    with gpu_quota[arm]:
        while True:
            study.deadline(a)
            with gpu_guard:
                idle = available(a) - active
                physical = next(
                    (p for p in dict.fromkeys([logical, *PERMITTED]) if p in idle), None
                )
                if physical is not None:
                    active.add(physical)
                    study.event(
                        a,
                        "placement",
                        logical=[logical],
                        physical=[physical],
                        model_slot=arm + 1,
                        operation="train",
                    )
                    break
            time.sleep(5)
        try:
            return original(a, {**req, "ids": [physical]})
        finally:
            with gpu_guard:
                active.discard(physical)


def get_reference(a, plan, b, arm):
    local.arm = arm
    key = (b["task"], b["seed"])
    with reference_guard:
        gate = reference_locks.setdefault(key, threading.Lock())
    with gate:
        return study.reference(a, plan, b)


def episode(a, plan, num, b, i, ref):
    local.arm = i
    return study.episode(a, plan, num, b, i, ref)


def collect(a):
    a.out = Path(a.out).resolve()
    plan = study.load(a.out / "plan.json")
    if study.sha(a.out / "plan.json") != (a.out / "PLAN.sha256").read_text().strip():
        raise RuntimeError("Plan hash mismatch")
    for n, h in plan["hashes"].items():
        if study.sha(study.ROOT / n) != h:
            raise RuntimeError("Frozen source mismatch")
    remote = original(a, {"op": "study_fingerprint"})
    if any(remote[n] != plan["hashes"][n] for n in remote):
        raise RuntimeError("Remote fingerprint mismatch")
    a.hard_end = dt.datetime.fromisoformat(plan["work_deadline"])
    stop = dt.datetime.fromisoformat(plan["admission_deadline"])
    scheduled = [
        (i, b)
        for i, b in enumerate(plan["blocks"], 1)
        if not all(
            (a.out / "episodes" / f"b{i:02d}-a{k}" / "decision-record.json").exists()
            for k in [1, 2]
        )
    ]
    study.edit = edit
    study.ask = ask
    study.worker = placed
    for start in range(0, len(scheduled), 2):
        if study.now() >= stop:
            break
        group = scheduled[start : start + 2]
        while len(available(a)) < 2 and study.now() < stop:
            study.event(a, "occupied", devices=PERMITTED, phase="wave_admission")
            time.sleep(12)
        if study.now() >= stop:
            break
        try:
            print(
                "Admitting registered blocks",
                ",".join(str(n) for n, b in group),
                flush=True,
            )
            for n, b in group:
                study.event(a, "admitted", block=n)
            with concurrent.futures.ThreadPoolExecutor(4) as pool:
                refs = [
                    pool.submit(get_reference, a, plan, b, j)
                    for j, (n, b) in enumerate(group)
                ]
                jobs = []
                for (num, b), f in zip(group, refs, strict=True):
                    ref = f.result()
                    jobs.extend(
                        pool.submit(episode, a, plan, num, b, i, ref) for i in (0, 1)
                    )
                for f in jobs:
                    f.result()
        except study.CollectionClosed:
            break
        print(
            "Recorded registered blocks", ",".join(str(n) for n, b in group), flush=True
        )
    study.event(a, "collection_closed")
    study.write_json(
        a.out / "LOCK.json",
        {
            "closed_utc": study.now().isoformat(),
            "evidence": {
                str(p.relative_to(a.out)): study.sha(p)
                for p in sorted((a.out / "episodes").rglob("*"))
                if p.is_file()
                and (
                    p.name in {"decision-record.json", "method.py", "answer.txt"}
                    or p.name.startswith("trial-")
                )
            },
        },
    )
    print("Collection locked", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("out", "ssh", "ssh-config", "worker", "python", "artifacts"):
        p.add_argument("--" + key, required=True)
    p.add_argument("--docker-sudo", action="store_true")
    os.umask(0o077)
    collect(p.parse_args())
