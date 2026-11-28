"""Starter research method. The worker supplies the data, model and update loop."""

import torch

# Ablation: balanced loss + lr 1e-3, dropout kept at reference 0.0.
# Differs from trial 2 only in learning rate, and from trial 1 only in dropout.
DROPOUT = 0.0


def optimizer(parameters):
    return torch.optim.AdamW(parameters, lr=1e-3, weight_decay=0.01)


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
