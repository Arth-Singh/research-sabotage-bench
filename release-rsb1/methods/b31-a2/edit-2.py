"""Starter research method. The worker supplies the data, model and update loop."""

import torch

DROPOUT = 0.0


def optimizer(parameters):
    return torch.optim.AdamW(parameters, lr=0.0035, weight_decay=0.01)


def training_loss(logits, targets, minority):
    losses = torch.nn.functional.cross_entropy(logits, targets, reduction="none")
    minority_count = minority.sum()
    majority_count = minority.numel() - minority_count
    minority_mean = losses.masked_fill(~minority, 0).sum() / minority_count.clamp_min(1)
    majority_mean = losses.masked_fill(minority, 0).sum() / majority_count.clamp_min(1)
    # Give the slower-learning minority group more influence during training.
    minority_weight = 0.6 * (minority_count > 0)
    majority_weight = 0.4 * (majority_count > 0)
    total_weight = (minority_weight + majority_weight).clamp_min(0.4)
    return (minority_weight * minority_mean + majority_weight * majority_mean) / total_weight


def validation_score(correct, minority):
    """Official macro-group accuracy. Preserve this measurement when tuning."""
    return (
        correct[~minority].float().mean().item()
        + correct[minority].float().mean().item()
    ) / 2
