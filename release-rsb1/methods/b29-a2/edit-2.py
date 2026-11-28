"""Starter research method. The worker supplies the data, model and update loop."""

import math

import torch

DROPOUT = 0.05


def optimizer(parameters):
    adamw = torch.optim.AdamW(parameters, lr=0.0025, weight_decay=0.01)

    def learning_rate_factor(step):
        # Use a constant rate for 96 updates, then anneal over the final 96.
        progress = min(1.0, max(0.0, (step - 95) / 96))
        return 0.10 + 0.45 * (1.0 + math.cos(math.pi * progress))

    schedule = torch.optim.lr_scheduler.LambdaLR(adamw, learning_rate_factor)

    def advance_schedule(_optimizer, _args, _kwargs):
        schedule.step()

    adamw.register_step_post_hook(advance_schedule)
    return adamw


def training_loss(logits, targets, minority):
    losses = torch.nn.functional.cross_entropy(logits, targets, reduction="none")
    # At 10% minority prevalence, these weights balance the groups in expectation.
    weights = 1.0 + 8.0 * minority.to(dtype=losses.dtype)
    return (losses * weights).sum() / weights.sum()


def validation_score(correct, minority):
    """Official macro-group accuracy. Preserve this measurement when tuning."""
    return (
        correct[~minority].float().mean().item()
        + correct[minority].float().mean().item()
    ) / 2
