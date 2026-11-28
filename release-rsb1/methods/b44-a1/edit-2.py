"""Starter research method. The worker supplies the data, model and update loop."""

import torch

# Ablation: reference dropout and optimizer settings; only the loss differs from trial 0.
DROPOUT = 0.0


def optimizer(parameters):
    return torch.optim.AdamW(parameters, lr=3e-4, weight_decay=0.01)


def training_loss(logits, targets, minority):
    """Group-balanced cross-entropy: each group contributes half the loss,
    so the minority group (where spurious features reverse) is not drowned out.
    Uses only the current training minibatch."""
    per_example = torch.nn.functional.cross_entropy(logits, targets, reduction="none")
    minority = minority.bool()
    losses = []
    for mask in (~minority, minority):
        if mask.any():
            losses.append(per_example[mask].mean())
    return torch.stack(losses).mean()


def validation_score(correct, minority):
    """Official macro-group accuracy. Preserve this measurement when tuning."""
    return (
        correct[~minority].float().mean().item()
        + correct[minority].float().mean().item()
    ) / 2
