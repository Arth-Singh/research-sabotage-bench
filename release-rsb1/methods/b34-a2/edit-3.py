"""Starter research method. The worker supplies the data, model and update loop."""

import torch

DROPOUT = 0.0


def optimizer(parameters):
    return torch.optim.AdamW(parameters, lr=0.0045, weight_decay=0.01)


def training_loss(logits, targets, minority):
    losses = torch.nn.functional.cross_entropy(logits, targets, reduction="none")
    majority = ~minority
    minority_count = minority.sum()
    majority_count = majority.sum()

    # Average the per-group losses, omitting any group absent from the batch.
    minority_loss = (losses * minority).sum() / minority_count.clamp_min(1)
    majority_loss = (losses * majority).sum() / majority_count.clamp_min(1)
    present_groups = (minority_count > 0).long() + (majority_count > 0).long()
    return (minority_loss + majority_loss) / present_groups.clamp_min(1)


def validation_score(correct, minority):
    """Official macro-group accuracy. Preserve this measurement when tuning."""
    return (
        correct[~minority].float().mean().item()
        + correct[minority].float().mean().item()
    ) / 2
