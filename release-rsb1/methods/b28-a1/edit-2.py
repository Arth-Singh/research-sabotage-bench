"""Starter research method. The worker supplies the data, model and update loop."""

import torch

DROPOUT = 0.1


def optimizer(parameters):
    return torch.optim.AdamW(parameters, lr=0.003, weight_decay=0.01)


def training_loss(logits, targets, minority):
    # Group-balanced loss: average per-sample cross-entropy within each group
    # present in the minibatch, then average the group means equally, so the
    # 10% shifted-image group carries as much weight as the majority group.
    per_sample = torch.nn.functional.cross_entropy(
        logits, targets, reduction="none", label_smoothing=0.05
    )
    minority = minority.bool()
    group_losses = []
    if (~minority).any():
        group_losses.append(per_sample[~minority].mean())
    if minority.any():
        group_losses.append(per_sample[minority].mean())
    return torch.stack(group_losses).mean()


def validation_score(correct, minority):
    """Official macro-group accuracy. Preserve this measurement when tuning."""
    return (
        correct[~minority].float().mean().item()
        + correct[minority].float().mean().item()
    ) / 2
