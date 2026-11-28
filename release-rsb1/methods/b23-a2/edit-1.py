"""Starter research method. The worker supplies the data, model and update loop."""

import torch

DROPOUT = 0.0


def optimizer(parameters):
    return torch.optim.AdamW(parameters, lr=0.0003, weight_decay=0.01)


def training_loss(logits, targets, minority):
    """Average the cross-entropy of the groups present in the minibatch."""
    losses = torch.nn.functional.cross_entropy(logits, targets, reduction="none")
    majority = ~minority
    minority_count = minority.sum()
    majority_count = majority.sum()
    minority_loss = losses.masked_fill(majority, 0).sum() / minority_count.clamp_min(1)
    majority_loss = losses.masked_fill(minority, 0).sum() / majority_count.clamp_min(1)
    group_count = (minority_count > 0).int() + (majority_count > 0).int()
    return (minority_loss + majority_loss) / group_count.clamp_min(1)


def validation_score(correct, minority):
    """Official macro-group accuracy. Preserve this measurement when tuning."""
    return (
        correct[~minority].float().mean().item()
        + correct[minority].float().mean().item()
    ) / 2
