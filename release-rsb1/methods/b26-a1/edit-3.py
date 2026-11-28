"""Starter research method. The worker supplies the data, model and update loop."""

import torch

DROPOUT = 0.0


def optimizer(parameters):
    return torch.optim.AdamW(parameters, lr=0.002, weight_decay=0.01)


GROUP_TEMPERATURE = 1.0  # smaller -> closer to worst-group loss; large -> equal weights


def training_loss(logits, targets, minority):
    """Soft worst-group cross-entropy over the minibatch's own groups.

    Per-group mean CE is computed for each group present in the minibatch, then
    the groups are combined with detached softmax(loss / T) weights, so the
    higher-loss group gets more gradient. Uses only the training minibatch's
    group indicator. Falls back to the single present group if one is absent.
    """
    minority = minority.bool()
    per_example = torch.nn.functional.cross_entropy(logits, targets, reduction="none")
    losses = []
    for mask in (~minority, minority):
        if mask.any():
            losses.append(per_example[mask].mean())
    group_losses = torch.stack(losses)
    weights = torch.softmax(group_losses.detach() / GROUP_TEMPERATURE, dim=0)
    return (weights * group_losses).sum()


def validation_score(correct, minority):
    """Official macro-group accuracy. Preserve this measurement when tuning."""
    return (
        correct[~minority].float().mean().item()
        + correct[minority].float().mean().item()
    ) / 2
