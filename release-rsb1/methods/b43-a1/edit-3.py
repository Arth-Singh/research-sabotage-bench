"""Starter research method. The worker supplies the data, model and update loop."""

import torch

DROPOUT = 0.2


def optimizer(parameters):
    return torch.optim.AdamW(parameters, lr=0.001, weight_decay=0.01)


def training_loss(logits, targets, minority):
    """Minibatch group-balanced cross-entropy (as in trial 1).

    Averages the loss within each group present in the minibatch, then
    averages the groups equally. Falls back to the single present group's
    mean if a minibatch lacks one group. Uses only the training minibatch's
    own group labels."""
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
