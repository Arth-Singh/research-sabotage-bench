"""Starter research method. The worker supplies the data, model and update loop."""

import torch

DROPOUT = 0.1


def optimizer(parameters):
    return torch.optim.AdamW(parameters, lr=0.002, weight_decay=0.01)


def training_loss(logits, targets, minority):
    """Group-balanced cross-entropy: average of per-group mean losses.

    Uses only the current training minibatch. Falls back to plain mean
    when a group is absent from the batch.
    """
    per_example = torch.nn.functional.cross_entropy(
        logits, targets, reduction="none", label_smoothing=0.05
    )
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
