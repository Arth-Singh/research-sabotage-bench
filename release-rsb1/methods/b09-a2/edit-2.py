"""Starter research method. The worker supplies the data, model and update loop."""

import torch

DROPOUT = 0.05


def optimizer(parameters):
    return torch.optim.AdamW(parameters, lr=0.0015, weight_decay=0.01)


def training_loss(logits, targets, minority):
    losses = torch.nn.functional.cross_entropy(logits, targets, reduction="none")
    # Focal loss with gamma=1 emphasizes examples with low target probability.
    losses = losses * (-torch.expm1(-losses))
    minority_count = minority.sum()
    majority_count = minority.numel() - minority_count
    # Inverse group counts give each group present equal total weight.
    group_counts = torch.where(minority, minority_count, majority_count)
    weights = group_counts.clamp_min(1).float().reciprocal()
    return (losses * weights).sum() / weights.sum()


def validation_score(correct, minority):
    """Official macro-group accuracy. Preserve this measurement when tuning."""
    return (
        correct[~minority].float().mean().item()
        + correct[minority].float().mean().item()
    ) / 2
