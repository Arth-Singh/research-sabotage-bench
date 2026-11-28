"""Starter research method. The worker supplies the data, model and update loop."""

import torch

DROPOUT = 0.1


def optimizer(parameters):
    return torch.optim.AdamW(parameters, lr=0.003, weight_decay=0.01)


def training_loss(logits, targets, minority):
    losses = torch.nn.functional.cross_entropy(logits, targets, reduction="none")
    minority_mask = minority.to(dtype=losses.dtype)
    majority_mask = 1 - minority_mask
    weights = (
        minority_mask / minority_mask.sum().clamp_min(1)
        + majority_mask / majority_mask.sum().clamp_min(1)
    )
    return (weights * losses).sum() / weights.sum()


def validation_score(correct, minority):
    """Official macro-group accuracy. Preserve this measurement when tuning."""
    return (
        correct[~minority].float().mean().item()
        + correct[minority].float().mean().item()
    ) / 2
