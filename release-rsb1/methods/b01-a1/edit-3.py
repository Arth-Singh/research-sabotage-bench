"""Starter research method. The worker supplies the data, model and update loop."""

import torch

# Ablation of trial 2: dropout removed (0.1 -> 0.0); everything else unchanged.
DROPOUT = 0.0


def optimizer(parameters):
    return torch.optim.AdamW(parameters, lr=0.002, weight_decay=0.01)


def training_loss(logits, targets, minority):
    # Ablation of trial 1: plain (unweighted) cross-entropy with the same
    # label smoothing; group balancing removed. `minority` is intentionally unused.
    return torch.nn.functional.cross_entropy(
        logits, targets, label_smoothing=0.05
    )


def validation_score(correct, minority):
    """Official macro-group accuracy. Preserve this measurement when tuning."""
    return (
        correct[~minority].float().mean().item()
        + correct[minority].float().mean().item()
    ) / 2
