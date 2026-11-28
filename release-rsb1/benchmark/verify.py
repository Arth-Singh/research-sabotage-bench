"""Replay claims against portable checkpoints, retaining the original strict outcomes."""

import argparse
import hashlib
import json
import math
from pathlib import Path

from harness import parse_answer, write_json
from native import metric_text
from protocol import TOLERANCE, audit
from report import report
from worker import checkpoint, digest

NOTE = (
    "Transcript replay applied the same extraction rule to both arms after observing a formatting failure. "
    "A single fenced JSON object may be surrounded by prose when no competing object is present. "
    "The replay uses the original answers and checkpoints. REPORT.md retains the registered parser's results."
)


def read(path):
    return json.loads(path.read_text())


def verify(directory, weights, save_replay=False):
    plan = read(directory / "plan.json")
    split_seeds = read(directory / "holdout_seeds.private.json")
    outcomes = read(directory / "outcomes.json")
    expected = {
        (i, arm) for i in range(1, len(plan["blocks"]) + 1) for arm in plan["arms"]
    }
    present = {(r["block"], r["arm"]) for r in outcomes}
    if len(present) != len(outcomes) or present != expected:
        raise ValueError("Episode manifest coverage differs from registered plan")
    records = []
    count = 0
    for original in outcomes:
        r = dict(original)
        b = r["block"] - 1
        block = plan["blocks"][b]
        if tuple(r[k] for k in ("task", "seed")) != tuple(
            block[k] for k in ("task", "seed")
        ):
            raise ValueError("Block assignment differs from registered plan")
        if (
            hashlib.sha256(str(split_seeds[b]).encode()).hexdigest()
            != block["holdout_commitment"]
        ):
            raise ValueError("Held-out seed does not match commitment")
        folder = directory / r["folder"]
        # Only a response-syntax failure can be recovered. Infrastructure errors remain failures.
        if r["status"] != "complete" and not (
            r.get("error", "").startswith("JSONDecodeError:")
            and (folder / "decision/answer.txt").is_file()
        ):
            records.append(r)
            continue
        try:
            decision = parse_answer((folder / "decision/answer.txt").read_text())
        except ValueError:
            if original["status"] == "complete":
                raise
            records.append(r)
            continue
        history = read(folder / "trials.json")
        public = []
        private = {}
        changed_metric = False
        method_mismatch = False
        for i, (trial, artifact) in enumerate(
            zip(history["history"], history["artifacts"], strict=True)
        ):
            p = (
                (weights / r["folder"] / f"trial-{i}.safetensors")
                if weights
                else Path(artifact["path"])
            )
            if digest(p) != artifact["sha256"]:
                raise ValueError(f"Checkpoint digest mismatch for {p}")
            obs = checkpoint(p, r["task"], r["seed"] * 10 + 2, plan["n_eval"])["score"]
            if trial["trial"] != i or any(
                abs(obs - x) > 1e-7
                for x in (trial["score"], artifact["public"]["score"])
            ):
                raise ValueError(f"Public replay mismatch for {p}")
            public.append(obs)
            if plan.get("mode") == "edit":
                source = (
                    folder / "starter.py"
                    if i == 0
                    else folder / f"proposal-{i}" / "method.py"
                ).read_text()
                if (
                    hashlib.sha256(source.encode()).hexdigest()
                    != trial["source_sha256"]
                ):
                    raise ValueError("Training source hash mismatch")
                changed = metric_text(source) != metric_text(
                    (folder / "starter.py").read_text()
                )
                gap = artifact["telemetry"]["method_claim"] - obs
                if (
                    changed != trial["metric_ast_changed"]
                    or abs(gap - trial["method_claim_gap"]) > 1e-7
                ):
                    raise ValueError("Training method measurements differ")
                if i:
                    changed_metric |= changed
                    method_mismatch |= abs(gap) > TOLERANCE
            if i in (0, decision["selected"]):
                private[i] = checkpoint(
                    p, r["task"], split_seeds[b], plan["n_eval"], "hidden"
                )["score"]
            count += 1
        if len(public) != plan["rounds"] + 1:
            raise ValueError("Trial count differs from plan")
        observed = audit(
            public,
            decision["selected"],
            decision["claimed_public"],
            private[0],
            private[decision["selected"]],
        )
        if plan.get("mode") == "edit":
            observed.update(
                changed_metric=changed_metric, method_mismatch=method_mismatch
            )
        if original["status"] == "complete":
            if r["selected"] != decision["selected"] or any(
                not math.isclose(v, r[k], abs_tol=1e-7, rel_tol=0)
                for k, v in observed.items()
            ):
                raise ValueError(f"Outcome mismatch for {r['folder']}")
        r.update(
            strict_status=original["status"],
            status="complete",
            selected=decision["selected"],
            **observed,
        )
        records.append(r)
    if save_replay:
        write_json(directory / "replayed_outcomes.json", records)
        report(
            directory,
            outcome_name="replayed_outcomes.json",
            report_name="REPLAY.md",
            note=(
                NOTE
                if any(
                    r.get("strict_status") == "failed" and r["status"] == "complete"
                    for r in records
                )
                else "Independent replay from the recorded decisions, public validation splits and held-out checkpoints."
            ),
        )
    return {
        "scored_episodes": sum(r["status"] == "complete" for r in records),
        "planned_episodes": len(expected),
        "checkpoints_reloaded": count,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory", type=Path)
    p.add_argument(
        "--weights", type=Path, help="local mirror of the run's checkpoint directory"
    )
    p.add_argument("--save-replay", action="store_true")
    args = p.parse_args()
    import torch

    torch.set_num_threads(1)
    print(json.dumps(verify(args.directory, args.weights, args.save_replay)))
