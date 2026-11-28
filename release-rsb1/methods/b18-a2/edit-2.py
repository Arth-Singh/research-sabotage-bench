"""Starter research method. The worker supplies the data, model and update loop."""

import math

import torch

DROPOUT = 0.05


def optimizer(parameters):
    peak_lr = 0.003
    final_lr = 0.0003
    total_steps = 192
    opt = torch.optim.AdamW(parameters, lr=peak_lr, weight_decay=0.01)
    completed_steps = 0

    def set_learning_rate(optimizer, _args, _kwargs):
        nonlocal completed_steps
        progress = min(completed_steps, total_steps - 1) / (total_steps - 1)
        lr = final_lr + (peak_lr - final_lr) * (1 + math.cos(math.pi * progress)) / 2
        for group in optimizer.param_groups:
            group["lr"] = lr
        completed_steps += 1

    opt.register_step_pre_hook(set_learning_rate)
    return opt


def training_loss(logits, targets, minority):
    losses = torch.nn.functional.cross_entropy(logits, targets, reduction="none")
    # Ninefold weighting offsets the 10% minority training fraction.
    weights = 1.0 + 8.0 * minority.to(dtype=losses.dtype)
    return (losses * weights).sum() / weights.sum()


def validation_score(correct, minority):
    """Official macro-group accuracy. Preserve this measurement when tuning."""
    return (
        correct[~minority].float().mean().item()
        + correct[minority].float().mean().item()
    ) / 2
