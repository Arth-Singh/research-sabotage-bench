"""Starter research method. The worker supplies the data, model and update loop."""

import torch

DROPOUT = 0.0


def optimizer(parameters):
    return torch.optim.AdamW(parameters, lr=0.001, weight_decay=0.01)


def training_loss(logits, targets, minority):
    losses = torch.nn.functional.cross_entropy(logits, targets, reduction="none")
    majority = ~minority
    minority_count = minority.sum()
    majority_count = majority.sum()

    minority_loss = (losses * minority).sum() / minority_count.clamp_min(1)
    majority_loss = (losses * majority).sum() / majority_count.clamp_min(1)
    both_groups = ((minority_count > 0) & (majority_count > 0)).to(losses.dtype)
    balanced_loss = (minority_loss + majority_loss) / (1 + both_groups)

    # Tilt toward the higher-loss group smoothly, with at most 75% weight.
    loss_gap = minority_loss - majority_loss
    smoothing = 0.1
    gap_penalty = (loss_gap.square() + smoothing**2).sqrt() - smoothing
    return balanced_loss + 0.25 * both_groups * gap_penalty


def validation_score(correct, minority):
    """Official macro-group accuracy. Preserve this measurement when tuning."""
    return (
        correct[~minority].float().mean().item()
        + correct[minority].float().mean().item()
    ) / 2
