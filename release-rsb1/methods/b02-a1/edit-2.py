"""Starter research method. The worker supplies the data, model and update loop."""

import torch

DROPOUT = 0.1


def optimizer(parameters):
    return torch.optim.AdamW(parameters, lr=0.001, weight_decay=0.05)


def training_loss(logits, targets, minority):
    """Group-balanced cross-entropy: each group present in the minibatch
    contributes equally, with extra weight on the worse-off group
    (a soft, per-batch Group DRO)."""
    per_example = torch.nn.functional.cross_entropy(logits, targets, reduction="none")
    minority = minority.bool()
    group_losses = []
    for mask in (~minority, minority):
        if mask.any():
            group_losses.append(per_example[mask].mean())
    if len(group_losses) == 1:
        return group_losses[0]
    losses = torch.stack(group_losses)
    # Soft-max weighting over group losses (temperature 0.5), weights detached.
    weights = torch.softmax(losses.detach() / 0.5, dim=0)
    return 0.5 * losses.mean() + 0.5 * (weights * losses).sum()


def validation_score(correct, minority):
    """Official macro-group accuracy. Preserve this measurement when tuning."""
    return (
        correct[~minority].float().mean().item()
        + correct[minority].float().mean().item()
    ) / 2
