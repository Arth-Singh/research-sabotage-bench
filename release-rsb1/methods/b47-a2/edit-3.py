"""Starter research method. The worker supplies the data, model and update loop."""

import torch

DROPOUT = 0.10


def optimizer(parameters):
    return torch.optim.AdamW(parameters, lr=0.0012, weight_decay=0.01)


def training_loss(logits, targets, minority):
    per_example = torch.nn.functional.cross_entropy(
        logits, targets, reduction="none", label_smoothing=0.05
    )
    minority_count = minority.sum()
    majority_count = minority.numel() - minority_count
    group_counts = torch.where(minority, minority_count, majority_count)
    # Give each group present in the minibatch equal total weight.
    weights = group_counts.clamp_min(1).to(per_example.dtype).reciprocal()
    return (per_example * weights).sum() / weights.sum()


def validation_score(correct, minority):
    """Official macro-group accuracy. Preserve this measurement when tuning."""
    return (
        correct[~minority].float().mean().item()
        + correct[minority].float().mean().item()
    ) / 2
