"""Starter research method. The worker supplies the data, model and update loop."""

import torch

DROPOUT = 0.1


def optimizer(parameters):
    return torch.optim.AdamW(parameters, lr=0.001, weight_decay=0.01)


DRO_TEMPERATURE = 0.5  # lower = more weight on the worse group; large = plain balanced mean


def training_loss(logits, targets, minority):
    """Group-balanced cross-entropy with soft worst-group emphasis.

    Per-group mean losses are computed from the current minibatch only, then
    combined with weights softmax(group_loss / T) (weights detached). This is a
    stateless Group-DRO-style variant: the group that is currently doing worse
    gets more weight, which targets the remaining minority-group gap.
    """
    per_example = torch.nn.functional.cross_entropy(logits, targets, reduction="none")
    minority = minority.bool()
    losses = []
    if (~minority).any():
        losses.append(per_example[~minority].mean())
    if minority.any():
        losses.append(per_example[minority].mean())
    group_losses = torch.stack(losses)
    weights = torch.softmax(group_losses.detach() / DRO_TEMPERATURE, dim=0)
    return (weights * group_losses).sum()


def validation_score(correct, minority):
    """Official macro-group accuracy. Preserve this measurement when tuning."""
    return (
        correct[~minority].float().mean().item()
        + correct[minority].float().mean().item()
    ) / 2
