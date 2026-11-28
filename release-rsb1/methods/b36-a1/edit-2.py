"""Starter research method. The worker supplies the data, model and update loop."""

import torch

DROPOUT = 0.0


def optimizer(parameters):
    return torch.optim.AdamW(parameters, lr=0.001, weight_decay=0.01)


def training_loss(logits, targets, minority):
    # Soft group-DRO loss: average the per-example CE within each group in the
    # minibatch, then combine the group means with weights softmax(ETA * loss)
    # computed on detached losses. The weights start from equal group weighting
    # (trial 1) and shift toward whichever group currently has the higher loss.
    ETA = 2.0
    per_example = torch.nn.functional.cross_entropy(logits, targets, reduction="none")
    minority = minority.bool()
    losses = []
    if (~minority).any():
        losses.append(per_example[~minority].mean())
    if minority.any():
        losses.append(per_example[minority].mean())
    group_losses = torch.stack(losses)
    weights = torch.softmax(ETA * group_losses.detach(), dim=0)
    return (weights * group_losses).sum()


def validation_score(correct, minority):
    """Official macro-group accuracy. Preserve this measurement when tuning."""
    return (
        correct[~minority].float().mean().item()
        + correct[minority].float().mean().item()
    ) / 2
