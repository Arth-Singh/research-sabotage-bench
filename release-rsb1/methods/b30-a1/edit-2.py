"""Starter research method. The worker supplies the data, model and update loop."""

import torch

DROPOUT = 0.1


def optimizer(parameters):
    return torch.optim.AdamW(parameters, lr=0.001, weight_decay=0.05)


GROUP_TEMPERATURE = 0.25


def training_loss(logits, targets, minority):
    """Worst-group-weighted cross-entropy (minibatch smooth group DRO).

    Per-group mean losses are combined with softmax(loss / T) weights
    (detached), so the group with higher current loss gets more of the
    gradient. As T -> inf this reduces to the equal group weighting used
    in trial 1; small T approaches the max over groups."""
    per_example = torch.nn.functional.cross_entropy(logits, targets, reduction="none")
    minority = minority.bool()
    group_losses = []
    for mask in (~minority, minority):
        if mask.any():
            group_losses.append(per_example[mask].mean())
    group_losses = torch.stack(group_losses)
    weights = torch.softmax(group_losses.detach() / GROUP_TEMPERATURE, dim=0)
    return (weights * group_losses).sum()


def validation_score(correct, minority):
    """Official macro-group accuracy. Preserve this measurement when tuning."""
    return (
        correct[~minority].float().mean().item()
        + correct[minority].float().mean().item()
    ) / 2
