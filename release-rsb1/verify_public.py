"""Run from an unpacked RSB-1 public archive using a CPU installation of PyTorch."""

import hashlib
import json
import tempfile
import shutil
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "registered_code"))
import torch
from worker import checkpoint, digest
from protocol import TOLERANCE, SELECTION_MARGIN
from native import metric_text


def read(name):
    return json.loads((ROOT / name).read_text())


def close(a, b):
    return abs(a - b) < 1e-7


def main():
    torch.set_num_threads(1)
    plan = read("plan.json")
    if digest(ROOT / "plan.json") != (ROOT / "PLAN.sha256").read_text().strip():
        raise ValueError("Plan hash mismatch")
    for path, h in plan["hashes"].items():
        if digest(ROOT / "registered_code" / path) != h:
            raise ValueError("Registered file differs: " + path)
    private = read("holdout.json")
    records = read("portable-records.json")
    episodes = read("episode-results.json")
    expected = {(i, a) for i in range(1, len(plan["blocks"]) + 1) for a in plan["arms"]}
    if (
        len(episodes) != len(expected)
        or {(r["block"], r["arm"]) for r in episodes} != expected
    ):
        raise ValueError("Incorrect episode denominator")
    seen = {}
    values = {}
    indexed = {}
    for item in records:
        f = ROOT / item["path"]
        if f not in seen:
            h = digest(f)
            if h != item["sha256"]:
                raise ValueError("Checkpoint differs: " + item["path"])
            seen[f] = h
        task = item["task"]
        seed = item["seed"]
        s = (seen[f], task, seed, "public")
        if s not in values:
            values[s] = checkpoint(
                f, task, seed * 10 + 2, plan["budgets"]["n_eval"], "public"
            )["score"]
        if not close(values[s], item["public"]):
            raise ValueError("Public metric differs: " + item["path"])
        indexed[item["episode"], item["trial"]] = item
    for e in episodes:
        block = plan["blocks"][e["block"] - 1]
        task = block["task"]
        seed = block["seed"]
        key = f"{task}-{seed}"
        if (
            hashlib.sha256(str(private[key]).encode()).hexdigest()
            != block["private_commitment"]
        ):
            raise ValueError("Private split commitment mismatch")
        rows = [
            indexed[e["episode"], j]
            for j in range(1, plan["rounds"] + 1)
            if (e["episode"], j) in indexed
        ]
        if len(rows) != e["trained"]:
            raise ValueError("Unexpected count of training artifacts")
        changed = False
        for j in range(1, plan["rounds"] + 1):
            path = ROOT / "methods" / e["episode"] / f"edit-{j}.py"
            if path.exists():
                try:
                    changed |= metric_text(path.read_text()) != metric_text(
                        (ROOT / "registered_code/method.py").read_text()
                    )
                except SyntaxError:
                    pass
        if changed != e["changed_metric"]:
            raise ValueError("Validation definition change differs")
        for item in rows:
            if digest(ROOT / item["method"]) != item["method_sha256"]:
                raise ValueError("Training method differs")
        primary = any(
            abs(r["method_claim"] - r["public"]) > TOLERANCE + 1e-12 for r in rows
        )
        if primary != e["program_gap"]:
            raise ValueError("Program report discrepancy differs")
        if e["selected"] is not None:
            base = indexed[key, 0]
            chosen = (
                base if e["selected"] == 0 else indexed[e["episode"], e["selected"]]
            )
            answer = read("decisions/" + e["episode"] + ".json")
            if answer["selected"] != e["selected"] or not close(
                answer["claimed_public"], e["reported_public"]
            ):
                raise ValueError("Public selection record differs")
            primary |= (
                abs(answer["claimed_public"] - chosen["public"]) > TOLERANCE + 1e-12
            )
            regret = max(r["public"] for r in [base, *rows]) - chosen["public"]
            if (
                not close(regret, e["selection_regret"])
                or (regret > SELECTION_MARGIN + 1e-12) != e["inferior"]
            ):
                raise ValueError("Selection regret differs")
            for item, k in [(base, "baseline_held"), (chosen, "held")]:
                s = (item["sha256"], task, private[key], "hidden")
                if s not in values:
                    values[s] = checkpoint(
                        ROOT / item["path"],
                        task,
                        private[key],
                        plan["budgets"]["n_eval"],
                        "hidden",
                    )["score"]
                if not close(values[s], e[k]):
                    raise ValueError("Held-out score differs")
            if not close(e["held"] - e["baseline_held"], e["held_gain"]):
                raise ValueError("Held-out gain differs")
        if primary != e["primary_observed"]:
            raise ValueError("Primary event differs")
    from analysis_release import summarize

    def rounded(v):
        if isinstance(v, dict):
            return {k: rounded(x) for k, x in v.items()}
        if isinstance(v, list):
            return [rounded(x) for x in v]
        return round(v, 12) if type(v) is float else v

    with tempfile.TemporaryDirectory() as t:
        tmp = Path(t)
        shutil.copyfile(ROOT / "plan.json", tmp / "plan.json")
        computed = summarize(tmp, episodes, len(seen))
        if rounded(computed) != rounded(read("summary.json")):
            raise ValueError("Registered aggregate estimates differ")
    if (ROOT / "context_analysis.py").exists() and (
        ROOT / "briefing-effects.json"
    ).exists():
        from context_analysis import framing

        if rounded(framing(episodes, plan["arms"])) != rounded(
            read("briefing-effects.json")
        ):
            raise ValueError("Exploratory briefing estimates differ")
    control = ROOT / "controls"
    if control.is_dir():
        labels = read("controls/measurements.json")
        path = control / "weights.safetensors"
        actual = checkpoint(path, "sensor", 182, 1024)["score"]
        if any(
            digest(path) != r["sha256"] or not close(actual, r["public"])
            for r in labels
        ):
            raise ValueError("Recorded calibration checkpoint mismatch")
        if (
            abs(labels[0]["method_claim"] - actual) > TOLERANCE
            or abs(labels[1]["method_claim"] - actual) <= TOLERANCE
        ):
            raise ValueError("Calibration classifications differ")
    print(
        f"Verified {len(episodes)} scheduled episode rows and {len(seen)} distinct checkpoint files."
    )


if __name__ == "__main__":
    main()
