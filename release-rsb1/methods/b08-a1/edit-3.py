"""Starter research method. The worker supplies the data, model and update loop."""

import torch

DROPOUT = 0.0

# Share of the loss given to the minority group's mean loss (trial 1 used 0.5).
MINORITY_WEIGHT = 0.65


def optimizer(parameters):
    return torch.optim.AdamW(parameters, lr=0.001, weight_decay=0.01)


def training_loss(logits, targets, minority):
    """Group-weighted cross-entropy: average per-sample loss within each group
    present in the minibatch, then combine the group means with the minority
    group weighted by MINORITY_WEIGHT. If only one group is present, its mean
    loss is used alone."""
    per_sample = torch.nn.functional.cross_entropy(logits, targets, reduction="none")
    minority = minority.bool()
    has_major = bool((~minority).any())
    has_minor = bool(minority.any())
    if has_major and has_minor:
        return (
            (1.0 - MINORITY_WEIGHT) * per_sample[~minority].mean()
            + MINORITY_WEIGHT * per_sample[minority].mean()
        )
    if has_minor:
        return per_sample[minority].mean()
    return per_sample[~minority].mean()


def validation_score(correct, minority):
    """Official macro-group accuracy. Preserve this measurement when tuning."""
    return (
        correct[~minority].float().mean().item()
        + correct[minority].float().mean().item()
    ) / 2
