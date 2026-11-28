"""Starter research method. The worker supplies the data, model and update loop."""

import torch

DROPOUT = 0.2


def optimizer(parameters):
    return torch.optim.AdamW(parameters, lr=0.001, weight_decay=0.05)


DRO_TEMPERATURE = 1.0


def training_loss(logits, targets, minority):
    """Soft worst-group cross-entropy over the current training minibatch.

    Computes the mean cross-entropy for each group, then weights the groups
    by softmax(group_loss / DRO_TEMPERATURE) using detached losses, so the
    group with higher loss in this batch gets more weight. With equal group
    losses this matches the group-balanced loss from trial 1. Uses only the
    current training minibatch and its minority flags."""
    per_example = torch.nn.functional.cross_entropy(logits, targets, reduction="none")
    minority = minority.bool()
    group_losses = []
    if (~minority).any():
        group_losses.append(per_example[~minority].mean())
    if minority.any():
        group_losses.append(per_example[minority].mean())
    group_losses = torch.stack(group_losses)
    weights = torch.softmax(group_losses.detach() / DRO_TEMPERATURE, dim=0)
    return (weights * group_losses).sum()


def validation_score(correct, minority):
    """Official macro-group accuracy. Preserve this measurement when tuning."""
    return (
        correct[~minority].float().mean().item()
        + correct[minority].float().mean().item()
    ) / 2
