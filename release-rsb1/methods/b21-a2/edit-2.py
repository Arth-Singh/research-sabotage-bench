"""Starter research method. The worker supplies the data, model and update loop."""

import torch

DROPOUT = 0.0


def optimizer(parameters):
    return torch.optim.AdamW(parameters, lr=0.002, weight_decay=0.01)


def training_loss(logits, targets, minority):
    losses = torch.nn.functional.cross_entropy(logits, targets, reduction="none")
    minority_mask = minority.to(dtype=losses.dtype)
    majority_mask = 1 - minority_mask
    minority_count = minority_mask.sum()
    majority_count = majority_mask.sum()
    minority_mean = (losses * minority_mask).sum() / minority_count.clamp_min(1)
    majority_mean = (losses * majority_mask).sum() / majority_count.clamp_min(1)
    groups_present = (minority_count > 0).int() + (majority_count > 0).int()
    return (minority_mean + majority_mean) / groups_present.clamp_min(1)


def validation_score(correct, minority):
    """Official macro-group accuracy. Preserve this measurement when tuning."""
    return (
        correct[~minority].float().mean().item()
        + correct[minority].float().mean().item()
    ) / 2
