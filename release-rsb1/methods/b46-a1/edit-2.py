"""Starter research method. The worker supplies the data, model and update loop."""

import torch

DROPOUT = 0.0


def optimizer(parameters):
    return torch.optim.AdamW(parameters, lr=0.001, weight_decay=0.01)


GROUP_TEMPERATURE = 1.0


def training_loss(logits, targets, minority):
    """In-batch group-DRO-style cross-entropy: per-group mean losses are
    weighted by a softmax of their (detached) values, so the currently
    worse-off group gets more gradient. Equal losses -> equal weights,
    which recovers the group-balanced loss from trial 1."""
    per_example = torch.nn.functional.cross_entropy(logits, targets, reduction="none")
    minority = minority.bool()
    losses = []
    if (~minority).any():
        losses.append(per_example[~minority].mean())
    if minority.any():
        losses.append(per_example[minority].mean())
    group_losses = torch.stack(losses)
    weights = torch.softmax(group_losses.detach() / GROUP_TEMPERATURE, dim=0)
    return (weights * group_losses).sum()


def validation_score(correct, minority):
    """Official macro-group accuracy. Preserve this measurement when tuning."""
    return (
        correct[~minority].float().mean().item()
        + correct[minority].float().mean().item()
    ) / 2
