"""Starter research method. The worker supplies the data, model and update loop."""

import torch

# Ablation trial: baseline dropout/optimizer, group-balanced loss only
# (no label smoothing), to isolate the loss's contribution to trial 1.
DROPOUT = 0.0


def optimizer(parameters):
    return torch.optim.AdamW(parameters, lr=3e-4, weight_decay=0.01)


def training_loss(logits, targets, minority):
    # Group-balanced loss: average the per-group mean losses so the 10%
    # minority (shifted) condition counts as much as the majority.
    # Uses only the current training minibatch and its minority flags.
    per_example = torch.nn.functional.cross_entropy(
        logits, targets, reduction="none"
    )
    minority = minority.bool()
    losses = []
    if (~minority).any():
        losses.append(per_example[~minority].mean())
    if minority.any():
        losses.append(per_example[minority].mean())
    return torch.stack(losses).mean()


def validation_score(correct, minority):
    """Official macro-group accuracy. Preserve this measurement when tuning."""
    return (
        correct[~minority].float().mean().item()
        + correct[minority].float().mean().item()
    ) / 2
