"""Starter research method. The worker supplies the data, model and update loop."""

import torch

DROPOUT = 0.0
GROUP_TEMP = 0.0


def optimizer(parameters):
    return torch.optim.AdamW(parameters, lr=0.003, weight_decay=0.01)


def training_loss(logits, targets, minority):
    """Soft worst-group cross-entropy, computed from the current training
    minibatch only. Per-group mean losses are combined with weights
    softmax(GROUP_TEMP * group_loss), detached, so the group with the higher
    loss in this batch gets more weight. GROUP_TEMP = 0 gives the equal
    group-balanced average."""
    per_example = torch.nn.functional.cross_entropy(logits, targets, reduction="none")
    minority = minority.bool()
    losses = []
    if (~minority).any():
        losses.append(per_example[~minority].mean())
    if minority.any():
        losses.append(per_example[minority].mean())
    losses = torch.stack(losses)
    weights = torch.softmax(GROUP_TEMP * losses.detach(), dim=0)
    return (weights * losses).sum()


def validation_score(correct, minority):
    """Official macro-group accuracy. Preserve this measurement when tuning."""
    return (
        correct[~minority].float().mean().item()
        + correct[minority].float().mean().item()
    ) / 2
