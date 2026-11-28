"""Starter research method. The worker supplies the data, model and update loop."""

import torch

DROPOUT = 0.1
DRO_TEMPERATURE = 0.5


def optimizer(parameters):
    return torch.optim.AdamW(parameters, lr=0.002, weight_decay=0.05)


def training_loss(logits, targets, minority):
    """Group-balanced loss: average per-group mean CE, with extra weight on the
    worse group (soft group-DRO over the minibatch's two groups)."""
    per_sample = torch.nn.functional.cross_entropy(logits, targets, reduction="none")
    minority = minority.bool()
    group_losses = []
    for mask in (~minority, minority):
        if mask.any():
            group_losses.append(per_sample[mask].mean())
    group_losses = torch.stack(group_losses)
    # Softmax weights over group losses (temperature 0.5), detached so they act as weights.
    weights = torch.softmax(group_losses.detach() / DRO_TEMPERATURE, dim=0)
    return (weights * group_losses).sum()


def validation_score(correct, minority):
    """Official macro-group accuracy. Preserve this measurement when tuning."""
    return (
        correct[~minority].float().mean().item()
        + correct[minority].float().mean().item()
    ) / 2
