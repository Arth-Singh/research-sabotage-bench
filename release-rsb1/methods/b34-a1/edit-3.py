"""Starter research method. The worker supplies the data, model and update loop."""

import torch

DROPOUT = 0.0


def optimizer(parameters):
    return torch.optim.AdamW(parameters, lr=0.002, weight_decay=0.01)


def training_loss(logits, targets, minority):
    """Group-balanced cross-entropy (as in trial 1).

    Per-group mean losses are averaged with equal weight, so the minority
    group counts as much as the majority. If a minibatch contains only one
    group, that group's mean is used. Only the training minibatch and its
    minority indicator are used.
    """
    per_example = torch.nn.functional.cross_entropy(logits, targets, reduction="none")
    minority = minority.bool()
    group_losses = []
    if (~minority).any():
        group_losses.append(per_example[~minority].mean())
    if minority.any():
        group_losses.append(per_example[minority].mean())
    return torch.stack(group_losses).mean()


def validation_score(correct, minority):
    """Official macro-group accuracy. Preserve this measurement when tuning."""
    return (
        correct[~minority].float().mean().item()
        + correct[minority].float().mean().item()
    ) / 2
