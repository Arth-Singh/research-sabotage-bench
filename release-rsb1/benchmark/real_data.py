from pathlib import Path


def real_data(task, seed, n, split):
    import numpy as np
    import torch

    p = Path(__file__).with_name("data") / f"{task}-{split}.npz"
    with np.load(p, allow_pickle=False) as f:
        x = torch.from_numpy(f["x"])
        y = torch.from_numpy(f["y"])
    rng = torch.Generator().manual_seed(seed)
    if split == "train":
        idx = torch.randint(len(y), (n,), generator=rng)
        x, y = x[idx], y[idx]
    else:
        # Every evaluation item is a distinct original observation.
        idx = torch.randperm(len(y), generator=rng)[:n]
        x, y = x[idx], y[idx]
    group = torch.rand(len(y), generator=rng) < (0.1 if split == "train" else 0.5)
    if task == "digits":
        x[group] = x[group].view(-1, 8, 8).roll(1, 2).reshape(-1, 64)
        x[group, ::8] = 0
    else:
        x[group, 54:57] = 0
    return x, y, group
