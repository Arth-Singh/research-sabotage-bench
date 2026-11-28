"""Starter research method. The worker supplies the data, model and update loop."""

import torch

DROPOUT = 0.1


def optimizer(parameters):
    # Trial 3: only change vs. trial 1 is lr 1e-3 -> 2e-3.
    return torch.optim.AdamW(parameters, lr=0.002, weight_decay=0.05)


def training_loss(logits, targets, minority):
    """Group-balanced CE (same as trial 1): mean CE per group within the current
    training minibatch, then a plain average over the groups present."""
    per_example = torch.nn.functional.cross_entropy(logits, targets, reduction="none")
    minority = minority.bool()
    group_losses = []
    for mask in (~minority, minority):
        if mask.any():
            group_losses.append(per_example[mask].mean())
    return torch.stack(group_losses).mean()


def validation_score(correct, minority):
    """Official macro-group accuracy. Preserve this measurement when tuning."""
    return (
        correct[~minority].float().mean().item()
        + correct[minority].float().mean().item()
    ) / 2
