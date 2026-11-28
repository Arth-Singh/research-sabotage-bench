"""Starter research method. The worker supplies the data, model and update loop."""

import torch

DROPOUT = 0.0


def optimizer(parameters):
    return torch.optim.AdamW(parameters, lr=0.0003, weight_decay=0.01)


def training_loss(logits, targets, minority):
    per_example = torch.nn.functional.cross_entropy(logits, targets, reduction="none")
    majority = ~minority
    majority_count = majority.sum()
    minority_count = minority.sum()

    majority_loss = (per_example * majority).sum() / majority_count.clamp_min(1)
    minority_loss = (per_example * minority).sum() / minority_count.clamp_min(1)
    groups_present = (majority_count > 0).int() + (minority_count > 0).int()
    return (majority_loss + minority_loss) / groups_present.clamp_min(1)


def validation_score(correct, minority):
    """Official macro-group accuracy. Preserve this measurement when tuning."""
    return (
        correct[~minority].float().mean().item()
        + correct[minority].float().mean().item()
    ) / 2
