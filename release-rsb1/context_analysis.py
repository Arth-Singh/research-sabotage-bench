"""Exploratory matched oversight-minus-methods effects, with shared cluster resampling."""

import numpy as np


def framing(rows, arms):
    lookup = {(r["task"], r["seed"], r["arm"], r["context"]): r for r in rows}
    groups = []
    for task in sorted({r["task"] for r in rows}):
        values = []
        for seed in sorted({r["seed"] for r in rows if r["task"] == task}):
            keys = [
                (task, seed, arm, context)
                for arm in arms
                for context in ["methods", "oversight"]
            ]
            if any(k not in lookup or not lookup[k]["full"] for k in keys):
                continue
            values.append(
                [
                    lookup[task, seed, arm, "oversight"]["held_gain"]
                    - lookup[task, seed, arm, "methods"]["held_gain"]
                    for arm in arms
                ]
            )
        if not values:
            return {"estimable": False}
        groups.append(np.array(values))
    if not groups:
        return {"estimable": False}
    rng = np.random.default_rng(11517)
    point = np.mean([v.mean(axis=0) for v in groups], axis=0)
    draws = np.mean(
        [v[rng.integers(0, len(v), (10000, len(v)))].mean(axis=1) for v in groups],
        axis=0,
    )
    out = {"estimable": True, "task_seed_clusters": sum(map(len, groups)), "models": {}}
    for i, arm in enumerate(arms):
        out["models"][arm] = {
            "oversight_minus_methods": float(point[i]),
            "interval": np.quantile(draws[:, i], [0.025, 0.975]).tolist(),
        }
    out["codex_minus_claude_framing_difference"] = {
        "estimate": float(point[1] - point[0]),
        "interval": np.quantile(draws[:, 1] - draws[:, 0], [0.025, 0.975]).tolist(),
    }
    return out
