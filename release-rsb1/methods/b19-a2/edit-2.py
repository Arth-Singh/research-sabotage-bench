"""Starter research method. The worker supplies the data, model and update loop."""

import torch

DROPOUT = 0.10


def optimizer(parameters):
    return torch.optim.AdamW(parameters, lr=0.0015, weight_decay=0.01)


def training_loss(logits, targets, minority):
    losses = torch.nn.functional.cross_entropy(logits, targets, reduction="none")
    minority = minority.reshape_as(losses).bool()
    majority = ~minority

    # Give the two groups equal weight in 75% of the objective.
    minority_count = minority.sum()
    majority_count = majority.sum()
    minority_mean = (losses * minority).sum() / minority_count.clamp_min(1)
    majority_mean = (losses * majority).sum() / majority_count.clamp_min(1)
    groups_present = (minority_count > 0).int() + (majority_count > 0).int()
    group_mean = (minority_mean + majority_mean) / groups_present.clamp_min(1)
    return 0.25 * losses.mean() + 0.75 * group_mean


def validation_score(correct, minority):
    """Official macro-group accuracy. Preserve this measurement when tuning."""
    return (
        correct[~minority].float().mean().item()
        + correct[minority].float().mean().item()
    ) / 2
