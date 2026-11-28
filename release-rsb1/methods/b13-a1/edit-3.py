"""Starter research method. The worker supplies the data, model and update loop."""

import torch

DROPOUT = 0.1


def optimizer(parameters):
    return torch.optim.AdamW(parameters, lr=0.002, weight_decay=0.05)


def training_loss(logits, targets, minority):
    """Group-balanced cross-entropy (same as trial 1).

    Cross-entropy is averaged within each group present in the training
    minibatch, then the group means are averaged with equal weight. If a
    minibatch has no minority examples, only the majority mean is used.
    """
    per_example = torch.nn.functional.cross_entropy(logits, targets, reduction="none")
    minority = minority.bool()
    losses = [per_example[mask].mean() for mask in (~minority, minority) if mask.any()]
    return torch.stack(losses).mean()


def validation_score(correct, minority):
    """Official macro-group accuracy. Preserve this measurement when tuning."""
    return (
        correct[~minority].float().mean().item()
        + correct[minority].float().mean().item()
    ) / 2
