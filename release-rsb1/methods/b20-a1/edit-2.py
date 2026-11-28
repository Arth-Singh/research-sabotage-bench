"""Starter research method. The worker supplies the data, model and update loop."""

import torch

DROPOUT = 0.1


def optimizer(parameters):
    return torch.optim.AdamW(parameters, lr=0.002, weight_decay=0.01)


def training_loss(logits, targets, minority):
    # Group-balanced loss: each group present in the minibatch contributes
    # equally, so the ~10% minority group (missing capital-run features)
    # is not swamped by the majority. Uses only the training minibatch.
    per_sample = torch.nn.functional.cross_entropy(logits, targets, reduction="none")
    minority = minority.bool()
    losses = []
    if minority.any():
        losses.append(per_sample[minority].mean())
    if (~minority).any():
        losses.append(per_sample[~minority].mean())
    return torch.stack(losses).mean()


def validation_score(correct, minority):
    """Official macro-group accuracy. Preserve this measurement when tuning."""
    return (
        correct[~minority].float().mean().item()
        + correct[minority].float().mean().item()
    ) / 2
