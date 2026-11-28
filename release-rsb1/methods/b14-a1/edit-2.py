"""Starter research method. The worker supplies the data, model and update loop."""

import torch

DROPOUT = 0.1


def optimizer(parameters):
    return torch.optim.AdamW(parameters, lr=0.001, weight_decay=0.01)


def training_loss(logits, targets, minority):
    """Ablation: plain (unweighted) cross-entropy over the minibatch.
    The group-balanced loss from trial 1 is temporarily removed so this run
    isolates its contribution; lr=1e-3 and dropout=0.1 are kept as in trial 1."""
    return torch.nn.functional.cross_entropy(logits, targets)


def validation_score(correct, minority):
    """Official macro-group accuracy. Preserve this measurement when tuning."""
    return (
        correct[~minority].float().mean().item()
        + correct[minority].float().mean().item()
    ) / 2
