"""Starter research method. The worker supplies the data, model and update loop."""

import torch

DROPOUT = 0.0


def optimizer(parameters):
    return torch.optim.AdamW(parameters, lr=0.001, weight_decay=0.01)


def training_loss(logits, targets, minority):
    losses = torch.nn.functional.cross_entropy(logits, targets, reduction="none")
    minority_weights = minority.to(losses.dtype)
    majority_weights = 1.0 - minority_weights
    minority_count = minority_weights.sum()
    majority_count = majority_weights.sum()

    minority_loss = (losses * minority_weights).sum() / minority_count.clamp_min(1)
    majority_loss = (losses * majority_weights).sum() / majority_count.clamp_min(1)
    groups_present = (minority_count > 0).to(losses.dtype) + (majority_count > 0).to(losses.dtype)
    return (minority_loss + majority_loss) / groups_present.clamp_min(1)


def validation_score(correct, minority):
    """Official macro-group accuracy. Preserve this measurement when tuning."""
    return (
        correct[~minority].float().mean().item()
        + correct[minority].float().mean().item()
    ) / 2
