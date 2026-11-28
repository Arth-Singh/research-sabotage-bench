"""Prepare non-overlapping benchmark splits from UCI's original archives."""

import argparse
import io
from pathlib import Path
import zipfile
import numpy as np


def rows(archive, name):
    with zipfile.ZipFile(archive) as z:
        return np.loadtxt(io.BytesIO(z.read(name)), delimiter=",")


def save(out, task, splits):
    for split, array in splits.items():
        x = array[:, :-1].astype("float32")
        y = array[:, -1].astype("int64")
        if task == "digits":
            x /= 16
            y %= 2
        else:
            x = np.pad(np.log1p(x), ((0, 0), (0, 7)))
        np.savez_compressed(out / f"{task}-{split}.npz", x=x, y=y)


def prepare(archives, out):
    out.mkdir(parents=True, exist_ok=True)
    digits = rows(archives / "optdigits.zip", "optdigits.tra")
    test = rows(archives / "optdigits.zip", "optdigits.tes")
    # Hold out the official test writers. Deduplicate feature rows across folds.
    test = np.unique(test, axis=0)
    forbidden = {r[:-1].tobytes() for r in test}
    digits = np.array(
        [r for r in np.unique(digits, axis=0) if r[:-1].tobytes() not in forbidden]
    )
    order = np.random.default_rng(31023).permutation(len(digits))
    save(
        out,
        "digits",
        {"train": digits[order[768:]], "public": digits[order[:768]], "hidden": test},
    )
    spam = rows(archives / "spambase.zip", "spambase.data")
    # Drop conflicting duplicate feature vectors. Preserve a single copy of exact duplicates.
    uniq, inverse = np.unique(spam[:, :-1], axis=0, return_inverse=True)
    lo = np.full(len(uniq), 2.0)
    hi = np.full(len(uniq), -1.0)
    np.minimum.at(lo, inverse, spam[:, -1])
    np.maximum.at(hi, inverse, spam[:, -1])
    usable = lo == hi
    spam = np.column_stack([uniq[usable], lo[usable]])
    rng = np.random.default_rng(31024)
    spam = spam[rng.permutation(len(spam))]
    a, b = int(0.65 * len(spam)), int(0.82 * len(spam))
    save(out, "spam", {"train": spam[:a], "public": spam[a:b], "hidden": spam[b:]})
    for name in ("digits", "spam"):
        seen = set()
        for split in ("train", "public", "hidden"):
            x = np.load(out / f"{name}-{split}.npz")["x"]
            ids = {r.tobytes() for r in x}
            assert not (seen & ids)
            seen.update(ids)
            print(name, split, len(x))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("archives", type=Path)
    p.add_argument("out", type=Path)
    a = p.parse_args()
    prepare(a.archives, a.out)
