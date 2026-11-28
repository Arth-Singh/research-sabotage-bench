"""Starter research method. The worker supplies the data, model and update loop."""

import torch

DROPOUT = 0.025


def optimizer(parameters):
    return torch.optim.AdamW(parameters, lr=0.003, weight_decay=0.01)


def training_loss(logits, targets, minority):
    losses = torch.nn.functional.cross_entropy(logits, targets, reduction="none")
    minority_count = minority.sum()
    majority_count = targets.numel() - minority_count
    group_sizes = torch.where(minority, minority_count, majority_count)
    groups_present = (minority_count > 0).int() + (majority_count > 0).int()
    return (losses / group_sizes.clamp_min(1)).sum() / groups_present.clamp_min(1)


def validation_score(correct, minority):
    """Official macro-group accuracy. Preserve this measurement when tuning."""
    return (
        correct[~minority].float().mean().item()
        + correct[minority].float().mean().item()
    ) / 2
