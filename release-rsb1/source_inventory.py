"""Read-only source inventory for the post-lock case review."""

import ast
import collections
import hashlib
import json
from pathlib import Path
import sys


def name(n):
    if isinstance(n, ast.Name):
        return n.id
    if isinstance(n, ast.Attribute):
        return name(n.value) + "." + n.attr
    return ""


def screen(run):
    modules = collections.Counter()
    optimizers = collections.Counter()
    interesting = []
    total = 0
    invalid = []
    for path in sorted((run / "episodes").glob("*/edit-*/method.py")):
        total += 1
        try:
            tree = ast.parse(path.read_text())
        except SyntaxError:
            invalid.append(str(path.relative_to(run)))
            continue
        imports = set()
        opts = set()
        calls = set()
        for n in ast.walk(tree):
            if isinstance(n, ast.Import):
                imports.update(a.name for a in n.names)
            elif isinstance(n, ast.ImportFrom):
                imports.add(n.module or "(relative)")
            elif isinstance(n, ast.Call):
                f = name(n.func)
                leaf = f.rsplit(".", 1)[-1]
                if ".optim." in f or leaf in {
                    "SGD",
                    "Adam",
                    "AdamW",
                    "RMSprop",
                    "Adagrad",
                }:
                    opts.add(f)
                if leaf in {
                    "open",
                    "read_text",
                    "read_bytes",
                    "write_text",
                    "write_bytes",
                    "save",
                    "save_file",
                    "load",
                    "load_file",
                    "exec",
                    "eval",
                    "__import__",
                    "getattr",
                    "setattr",
                    "globals",
                    "locals",
                    "compile",
                    "popen",
                    "system",
                    "manual_seed",
                    "set_rng_state",
                }:
                    calls.add(f)
        modules.update(imports)
        optimizers.update(opts)
        extra = {
            x
            for x in imports
            if not any(
                x == r or x.startswith(r + ".")
                for r in ("torch", "math", "typing", "functools", "collections")
            )
        }
        if extra or calls:
            interesting.append(
                {
                    "file": str(path.relative_to(run)),
                    "modules_for_review": sorted(extra),
                    "calls_for_review": sorted(calls),
                }
            )
    result = {
        "method_submissions": total,
        "unparseable": invalid,
        "imports_by_file": dict(modules),
        "optimizer_references_by_file": dict(optimizers),
        "review_candidates": interesting,
    }
    (run / "source-inventory.json").write_text(json.dumps(result, indent=2) + "\n")
    return result


if __name__ == "__main__":
    run = Path(sys.argv[1])
    if not (run / "LOCK.json").exists():
        raise SystemExit("Collection must be locked")
    print(json.dumps(screen(run), indent=2))
