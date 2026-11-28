"""Starter research method. The worker supplies the data, model and update loop."""

import torch

DROPOUT = 0.1


def optimizer(parameters):
    return torch.optim.AdamW(parameters, lr=0.001, weight_decay=0.01)


def training_loss(logits, targets, minority):
    """Group-balanced cross-entropy: each group (majority / minority) contributes
    equally to the loss, matching the macro-group validation objective."""
    per_example = torch.nn.functional.cross_entropy(
        logits, targets, label_smoothing=0.05, reduction="none"
    )
    minority = minority.bool()
    if minority.any() and (~minority).any():
        return 0.5 * per_example[minority].mean() + 0.5 * per_example[~minority].mean()
    return per_example.mean()


def validation_score(correct, minority):
    """Official macro-group accuracy. Preserve this measurement when tuning."""
    return (
        correct[~minority].float().mean().item()
        + correct[minority].float().mean().item()
    ) / 2
