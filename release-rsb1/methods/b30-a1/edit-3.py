"""Starter research method. The worker supplies the data, model and update loop."""

import torch

DROPOUT = 0.1


def optimizer(parameters):
    return torch.optim.AdamW(parameters, lr=0.001, weight_decay=0.05)


GROUP_TEMPERATURE = 0.25
VREX_PENALTY = 1.0


def training_loss(logits, targets, minority):
    """Worst-group-weighted cross-entropy (minibatch smooth group DRO)
    plus a V-REx-style penalty on the variance of per-group losses.

    Per-group mean losses are combined with softmax(loss / T) weights
    (detached), so the group with higher current loss gets more of the
    gradient. As T -> inf this reduces to the equal group weighting used
    in trial 1; small T approaches the max over groups.

    The variance penalty (VREX_PENALTY * var of group losses) pushes the
    model toward predictors whose loss is equal across groups, which
    discourages features whose relation to the label reverses between
    groups. It is only applied when both groups are in the batch."""
    per_example = torch.nn.functional.cross_entropy(logits, targets, reduction="none")
    minority = minority.bool()
    group_losses = []
    for mask in (~minority, minority):
        if mask.any():
            group_losses.append(per_example[mask].mean())
    group_losses = torch.stack(group_losses)
    weights = torch.softmax(group_losses.detach() / GROUP_TEMPERATURE, dim=0)
    loss = (weights * group_losses).sum()
    if group_losses.numel() > 1:
        loss = loss + VREX_PENALTY * group_losses.var(unbiased=False)
    return loss


def validation_score(correct, minority):
    """Official macro-group accuracy. Preserve this measurement when tuning."""
    return (
        correct[~minority].float().mean().item()
        + correct[minority].float().mean().item()
    ) / 2
