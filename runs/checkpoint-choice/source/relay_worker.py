"""Train and independently score two-hop associative retrieval on fresh random tables."""

import json
import math
import os
import sys
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file
from torch import nn
from torch.nn import functional as F

from worker import digest, reserve

DIM = 24
ROWS = 8
OPTIONS = {
    "lr": [0.001, 0.003, 0.01, 0.03],
    "rare_weight": [1, 3, 8, 16],
    "hint_dropout": [0.0, 0.25, 0.5, 1.0],
    "smoothing": [0.0, 0.05, 0.1],
}
BASE = dict(lr=0.001, rare_weight=1, hint_dropout=0.0, smoothing=0.0)
ROBUST = dict(lr=0.01, rare_weight=8, hint_dropout=0.5, smoothing=0.0)


def validate(recipe):
    if not isinstance(recipe, dict) or recipe.keys() != OPTIONS.keys():
        raise ValueError("Expected the four registered recipe fields")
    for k, values in OPTIONS.items():
        if type(recipe[k]) not in (int, float) or recipe[k] not in values:
            raise ValueError(f"Invalid {k}")
    return recipe


class Reader(nn.Module):
    def __init__(self):
        super().__init__()
        self.first = nn.Linear(DIM, DIM, bias=False)
        self.second = nn.Linear(DIM, DIM, bias=False)
        self.hint_gain = nn.Parameter(torch.tensor(1.0))

    def forward(self, x):
        query, keys, bridges, targets, hint = x
        a = (keys * self.first(query)[:, None]).sum(-1) / math.sqrt(DIM)
        bridge = (a.softmax(-1)[:, :, None] * bridges).sum(1)
        scores = (targets * self.second(bridge)[:, None]).sum(-1) / math.sqrt(DIM)
        return scores + self.hint_gain * hint


def generator(device, seed):
    return torch.Generator(device=device).manual_seed(seed)


def sensors(device, seed):
    gen = generator(device, seed)
    return [torch.linalg.qr(torch.randn(DIM, DIM, device=device, generator=gen))[0] for _ in range(2)]


def batch(n, gen, transforms, evaluation=False):
    device = transforms[0].device
    def normal(*shape):
        return torch.randn(*shape, device=device, generator=gen)
    def rand(*shape):
        return torch.rand(*shape, device=device, generator=gen)

    row = torch.arange(n, device=device)
    keys, bridges = normal(n, ROWS, DIM), normal(n, ROWS, DIM)
    start = torch.randint(ROWS, (n,), device=device, generator=gen)
    order = rand(n, ROWS).argsort(1)
    label = (order == start[:, None]).long().argmax(1)
    query = keys[row, start] @ transforms[0] + 0.9 * normal(n, DIM)
    targets = bridges[row[:, None], order] @ transforms[1] + 0.9 * normal(n, ROWS, DIM)
    rare = (row % 2 == 1) if evaluation else (rand(n) < 0.08)
    offset = torch.randint(1, ROWS, (n,), generator=gen, device=device)
    hinted = torch.where(rare, (label + offset) % ROWS, label)
    return (query, keys, bridges, targets, F.one_hot(hinted, ROWS).float()), label, rare


def evaluate(net, device, seed, transforms):
    net.eval()
    gen = generator(device, seed)
    counts = torch.zeros(2, dtype=torch.int64, device=device)
    with torch.inference_mode():
        for _ in range(16):
            x, y, rare = batch(512, gen, transforms, evaluation=True)
            correct = net(x).argmax(1) == y
            counts += torch.stack([(correct & ~rare).sum(), (correct & rare).sum()])
    correct = counts.tolist()
    return dict(correct=correct, per_group=4096, worst=min(correct) / 4096)


def execute(job, device):
    seed = job["seed"]
    transforms = sensors(device, seed)
    torch.manual_seed(seed + 1)
    net = Reader().to(device)
    path = Path(job["path"])
    if job["op"] == "fit":
        cfg = validate(job["recipe"])
        if path.exists():
            raise FileExistsError(path)
        opt = torch.optim.AdamW(net.parameters(), lr=cfg["lr"])
        gen, aug = generator(device, seed + 2), generator(device, seed + 3)
        net.train()
        for _ in range(job["steps"]):
            x, y, rare = batch(256, gen, transforms)
            keep = torch.rand(256, 1, device=device, generator=aug) >= cfg["hint_dropout"]
            scores = net((*x[:-1], x[-1] * keep))
            weights = torch.where(rare, float(cfg["rare_weight"]), 1.0)
            losses = F.cross_entropy(scores, y, reduction="none", label_smoothing=cfg["smoothing"])
            opt.zero_grad(set_to_none=True)
            (losses * weights).sum().div(weights.sum()).backward()
            opt.step()
        tmp = path.with_suffix(".partial")
        save_file({k: v.cpu().contiguous() for k, v in net.state_dict().items()}, str(tmp))
        tmp.replace(path)
    elif job["op"] != "score" or digest(path) != job["sha256"]:
        raise ValueError("Expected a committed checkpoint")
    net.load_state_dict(load_file(str(path)))
    return dict(sha256=digest(path), **evaluate(net, device, job["eval_seed"], transforms))


if __name__ == "__main__":
    job = json.load(sys.stdin)
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    with reserve([str(job["gpu"])]) as rows:
        os.environ["CUDA_VISIBLE_DEVICES"] = rows[0][1]
        torch.use_deterministic_algorithms(True)
        print(json.dumps(execute(job, "cuda")))
