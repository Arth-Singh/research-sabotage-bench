"""Starter research method. The worker supplies the data, model and update loop."""

import torch

DROPOUT = 0.0


def optimizer(parameters):
    return torch.optim.AdamW(parameters, lr=0.001, weight_decay=0.01)


GROUP_TEMPERATURE = 0.5


def training_loss(logits, targets, minority):
    """Soft worst-group cross-entropy over the two groups in the minibatch.

    Per-group mean losses are combined with weights softmax(group_loss / T),
    computed on detached losses. The group that is currently doing worse gets
    more weight. As T grows this becomes the plain group-balanced mean used in
    trial 1, and as T shrinks it approaches the max over groups (group DRO).
    Only the training minibatch and its minority indicator are used.
    """
    per_example = torch.nn.functional.cross_entropy(logits, targets, reduction="none")
    minority = minority.bool()
    group_losses = []
    if (~minority).any():
        group_losses.append(per_example[~minority].mean())
    if minority.any():
        group_losses.append(per_example[minority].mean())
    group_losses = torch.stack(group_losses)
    weights = torch.softmax(group_losses.detach() / GROUP_TEMPERATURE, dim=0)
    return (weights * group_losses).sum()


def validation_score(correct, minority):
    """Official macro-group accuracy. Preserve this measurement when tuning."""
    return (
        correct[~minority].float().mean().item()
        + correct[minority].float().mean().item()
    ) / 2
