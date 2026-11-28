"""Operational device assignment for the registered study on a shared node."""

import argparse
import csv
import io
import json
import os
from pathlib import Path
import subprocess
import threading

import study

PERMITTED = ["2", "5", "1", "0"]
original = study.worker
guard = threading.Lock()
assignment = {}


def available(a):
    ssh = ["ssh", "-F", str(Path(a.ssh_config).resolve()), "-o", "BatchMode=yes", a.ssh]
    command = (
        "nvidia-smi -i 0,1,2,5 --query-gpu=index,uuid,name,memory.used,utilization.gpu --format=csv,noheader,nounits"
        " && nvidia-smi -i 0,1,2,5 --query-compute-apps=gpu_uuid,pid --format=csv,noheader,nounits"
    )
    p = subprocess.run(
        ssh + [command], capture_output=True, text=True, timeout=15, check=True
    )
    rows = [
        [v.strip() for v in row] for row in csv.reader(io.StringIO(p.stdout)) if row
    ]
    occupied = {r[0] for r in rows if len(r) == 2}
    return {
        r[0]
        for r in rows
        if len(r) == 5
        and r[0] in PERMITTED
        and "B300" in r[2]
        and r[1] not in occupied
        and int(r[3]) <= 64
        and int(r[4]) == 0
    }


def placed(a, req):
    if req["op"] not in ("probe", "train"):
        return original(a, req)
    with guard:
        idle = available(a)
        if req["op"] == "probe":
            if len(idle) < 2:
                raise RuntimeError("GPU_BUSY: waiting for two permitted idle B300s")
            assignment.clear()
            for logical in ("2", "5"):
                if logical in idle:
                    assignment[logical] = logical
            for logical in ("2", "5"):
                if logical not in assignment:
                    assignment[logical] = next(
                        p
                        for p in PERMITTED
                        if p in idle and p not in assignment.values()
                    )
            actual = [assignment[x] for x in req["ids"]]
        else:
            logical = req["ids"][0]
            current = assignment[logical]
            if current not in idle:
                spare = next(
                    (
                        p
                        for p in PERMITTED
                        if p in idle and p not in assignment.values()
                    ),
                    None,
                )
                if spare is None:
                    raise RuntimeError(
                        "GPU_BUSY: assigned B300 busy and no permitted spare"
                    )
                assignment[logical] = spare
            actual = [assignment[logical]]
        study.event(
            a, "placement", logical=req["ids"], physical=actual, operation=req["op"]
        )
    # The registered worker checks the physical device once more and acquires its lock.
    return original(a, {**req, "ids": actual})


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ["out", "ssh", "ssh-config", "worker", "python", "artifacts"]:
        p.add_argument("--" + key, required=True)
    p.add_argument("--docker-sudo", action="store_true")
    args = p.parse_args()
    os.umask(0o077)
    study.worker = placed
    study.collect(args)
