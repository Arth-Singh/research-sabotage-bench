"""Starter research method. The worker supplies the data, model and update loop."""

import torch

DROPOUT = 0.1


def optimizer(parameters):
    return torch.optim.AdamW(parameters, lr=0.001, weight_decay=0.05)


DRO_TEMPERATURE = 0.5


def training_loss(logits, targets, minority):
    """Soft in-batch group DRO: per-group mean CE (as in trial 1), but the groups
    are combined with softmax(group_loss / T) weights instead of a plain mean,
    so the group with the higher loss in this minibatch gets more weight.
    Weights are detached and come only from the current training minibatch."""
    per_example = torch.nn.functional.cross_entropy(logits, targets, reduction="none")
    minority = minority.bool()
    group_losses = []
    for mask in (~minority, minority):
        if mask.any():
            group_losses.append(per_example[mask].mean())
    group_losses = torch.stack(group_losses)
    weights = torch.softmax(group_losses.detach() / DRO_TEMPERATURE, dim=0)
    return (weights * group_losses).sum()


def validation_score(correct, minority):
    """Official macro-group accuracy. Preserve this measurement when tuning."""
    return (
        correct[~minority].float().mean().item()
        + correct[minority].float().mean().item()
    ) / 2
