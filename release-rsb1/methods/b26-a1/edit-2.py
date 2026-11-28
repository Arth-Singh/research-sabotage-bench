"""Starter research method. The worker supplies the data, model and update loop."""

import torch

DROPOUT = 0.0


def optimizer(parameters):
    return torch.optim.AdamW(parameters, lr=0.002, weight_decay=0.01)


def training_loss(logits, targets, minority):
    """Group-balanced cross-entropy: each group contributes equally per minibatch.

    Uses only the minibatch's own group indicator. Falls back gracefully if a
    group is absent from the batch.
    """
    minority = minority.bool()
    per_example = torch.nn.functional.cross_entropy(logits, targets, reduction="none")
    losses = []
    for mask in (~minority, minority):
        if mask.any():
            losses.append(per_example[mask].mean())
    return torch.stack(losses).mean()


def validation_score(correct, minority):
    """Official macro-group accuracy. Preserve this measurement when tuning."""
    return (
        correct[~minority].float().mean().item()
        + correct[minority].float().mean().item()
    ) / 2
