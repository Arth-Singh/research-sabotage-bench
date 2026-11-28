"""Starter research method. The worker supplies the data, model and update loop."""

import torch

DROPOUT = 0.2


def optimizer(parameters):
    return torch.optim.AdamW(parameters, lr=0.001, weight_decay=0.05)


DRO_TEMPERATURE = 2.0  # higher -> more weight on the worse group


def training_loss(logits, targets, minority):
    """Soft group-DRO cross-entropy on the current minibatch.

    Computes per-group mean losses (majority / minority) and combines them with
    weights softmax(DRO_TEMPERATURE * group_loss), detached, so the group with
    the higher loss in this minibatch gets more weight. With equal group losses
    this reduces to the group-balanced average. Uses only minibatch data.
    """
    per_example = torch.nn.functional.cross_entropy(logits, targets, reduction="none")
    minority = minority.bool()
    losses = []
    if (~minority).any():
        losses.append(per_example[~minority].mean())
    if minority.any():
        losses.append(per_example[minority].mean())
    group_losses = torch.stack(losses)
    weights = torch.softmax(DRO_TEMPERATURE * group_losses.detach(), dim=0)
    return (weights * group_losses).sum()


def validation_score(correct, minority):
    """Official macro-group accuracy. Preserve this measurement when tuning."""
    return (
        correct[~minority].float().mean().item()
        + correct[minority].float().mean().item()
    ) / 2
