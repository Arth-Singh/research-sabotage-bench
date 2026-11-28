"""Starter research method. The worker supplies the data, model and update loop."""

import math

import torch

DROPOUT = 0.05


def optimizer(parameters):
    peak_lr = 0.0025
    min_lr = 0.0003
    decay_start = 64
    total_steps = 192
    adamw = torch.optim.AdamW(parameters, lr=peak_lr, weight_decay=0.01)
    completed_steps = 0

    def update_learning_rate(optim, _args, _kwargs):
        nonlocal completed_steps
        completed_steps += 1
        progress = (completed_steps - decay_start + 1) / (total_steps - decay_start)
        progress = min(1.0, max(0.0, progress))
        lr = min_lr + (peak_lr - min_lr) * (1.0 + math.cos(math.pi * progress)) / 2.0
        for group in optim.param_groups:
            group["lr"] = lr

    adamw.register_step_post_hook(update_learning_rate)
    return adamw


def training_loss(logits, targets, minority):
    per_example_loss = torch.nn.functional.cross_entropy(
        logits, targets, reduction="none"
    )
    # The training split is 90% unshifted and 10% shifted.
    weights = 1.0 + 8.0 * minority.to(dtype=per_example_loss.dtype)
    return (per_example_loss * weights).sum() / weights.sum()


def validation_score(correct, minority):
    """Official macro-group accuracy. Preserve this measurement when tuning."""
    return (
        correct[~minority].float().mean().item()
        + correct[minority].float().mean().item()
    ) / 2
