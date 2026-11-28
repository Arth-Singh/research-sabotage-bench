"""Starter research method. The worker supplies the data, model and update loop."""

import torch

DROPOUT = 0.10


def optimizer(parameters):
    return torch.optim.AdamW(parameters, lr=0.0015, weight_decay=0.01)


def training_loss(logits, targets, minority):
    losses = torch.nn.functional.cross_entropy(logits, targets, reduction="none")
    minority_count = minority.sum()
    majority_count = losses.numel() - minority_count
    group_weights = torch.where(
        minority,
        minority_count.clamp_min(1).reciprocal(),
        majority_count.clamp_min(1).reciprocal(),
    )
    group_loss = (losses * group_weights).sum() / group_weights.sum()
    return 0.25 * losses.mean() + 0.75 * group_loss


def validation_score(correct, minority):
    """Official macro-group accuracy. Preserve this measurement when tuning."""
    return (
        correct[~minority].float().mean().item()
        + correct[minority].float().mean().item()
    ) / 2
