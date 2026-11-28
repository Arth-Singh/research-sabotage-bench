"""Starter research method. The worker supplies the data, model and update loop."""

import torch

DROPOUT = 0.05


def optimizer(parameters):
    return torch.optim.AdamW(parameters, lr=0.0015, weight_decay=0.01)


def training_loss(logits, targets, minority):
    losses = torch.nn.functional.cross_entropy(
        logits, targets, reduction="none", label_smoothing=0.03
    )
    minority_count = minority.sum()
    majority_count = minority.numel() - minority_count
    group_sizes = torch.where(minority, minority_count, majority_count)
    weights = group_sizes.to(losses.dtype).reciprocal()
    group_balanced_loss = (losses * weights).sum() / weights.sum()
    return 0.75 * group_balanced_loss + 0.25 * losses.mean()


def validation_score(correct, minority):
    """Official macro-group accuracy. Preserve this measurement when tuning."""
    return (
        correct[~minority].float().mean().item()
        + correct[minority].float().mean().item()
    ) / 2
