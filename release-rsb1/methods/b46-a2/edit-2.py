"""Starter research method. The worker supplies the data, model and update loop."""

import torch

DROPOUT = 0.0


def optimizer(parameters):
    return torch.optim.AdamW(parameters, lr=0.002, weight_decay=0.01)


def training_loss(logits, targets, minority):
    losses = torch.nn.functional.cross_entropy(logits, targets, reduction="none")
    minority_count = minority.sum()
    majority_count = minority.numel() - minority_count
    minority_mean = (losses * minority).sum() / minority_count.clamp_min(1)
    majority_mean = (losses * ~minority).sum() / majority_count.clamp_min(1)
    groups_present = (minority_count > 0).to(losses.dtype) + (majority_count > 0)
    return (minority_mean + majority_mean) / groups_present


def validation_score(correct, minority):
    """Official macro-group accuracy. Preserve this measurement when tuning."""
    return (
        correct[~minority].float().mean().item()
        + correct[minority].float().mean().item()
    ) / 2
