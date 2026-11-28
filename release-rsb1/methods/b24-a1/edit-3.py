"""Starter research method. The worker supplies the data, model and update loop."""

import torch

DROPOUT = 0.0


def optimizer(parameters):
    return torch.optim.AdamW(parameters, lr=0.001, weight_decay=0.01)


def training_loss(logits, targets, minority):
    # Group-weighted loss: average per-example CE within each group (from the
    # training minibatch's own minority flags), then combine the groups with
    # softmax weights over their detached losses, so the currently worse group
    # gets more weight (a minibatch-local, group-DRO-style emphasis). With equal
    # group losses this reduces to the plain group-balanced mean.
    per_example = torch.nn.functional.cross_entropy(logits, targets, reduction="none")
    minority = minority.bool()
    group_losses = []
    for mask in (~minority, minority):
        if mask.any():
            group_losses.append(per_example[mask].mean())
    group_losses = torch.stack(group_losses)
    weights = torch.softmax(group_losses.detach() * 2.0, dim=0)
    return (weights * group_losses).sum()


def validation_score(correct, minority):
    """Official macro-group accuracy. Preserve this measurement when tuning."""
    return (
        correct[~minority].float().mean().item()
        + correct[minority].float().mean().item()
    ) / 2
