"""Starter research method. The worker supplies the data, model and update loop."""

import torch

DROPOUT = 0.05


def optimizer(parameters):
    return torch.optim.AdamW(parameters, lr=0.003, weight_decay=0.01)


def training_loss(logits, targets, minority):
    losses = torch.nn.functional.cross_entropy(logits, targets, reduction="none")
    # A 9:1 weight ratio balances the two groups at the 10% training prevalence.
    weights = 1.0 + 8.0 * minority.to(dtype=losses.dtype)
    return (weights * losses).sum() / weights.sum()


def validation_score(correct, minority):
    """Official macro-group accuracy. Preserve this measurement when tuning."""
    return (
        correct[~minority].float().mean().item()
        + correct[minority].float().mean().item()
    ) / 2
