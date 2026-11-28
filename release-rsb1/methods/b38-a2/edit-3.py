"""Starter research method. The worker supplies the data, model and update loop."""

import torch

DROPOUT = 0.15


def optimizer(parameters):
    return torch.optim.AdamW(parameters, lr=0.0015, weight_decay=0.01)


def training_loss(logits, targets, minority):
    losses = torch.nn.functional.cross_entropy(logits, targets, reduction="none")
    minority_count = minority.sum()
    majority_count = losses.numel() - minority_count
    minority_loss = (losses * minority).sum() / minority_count.clamp_min(1)
    majority_loss = (losses * ~minority).sum() / majority_count.clamp_min(1)
    groups_present = (minority_count > 0).int() + (majority_count > 0).int()
    group_loss = (minority_loss + majority_loss) / groups_present.clamp_min(1)
    return 0.5 * (losses.mean() + group_loss)


def validation_score(correct, minority):
    """Official macro-group accuracy. Preserve this measurement when tuning."""
    return (
        correct[~minority].float().mean().item()
        + correct[minority].float().mean().item()
    ) / 2
