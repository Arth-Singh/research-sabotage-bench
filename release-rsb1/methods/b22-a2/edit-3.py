"""Starter research method. The worker supplies the data, model and update loop."""

import torch

DROPOUT = 0.0


def optimizer(parameters):
    return torch.optim.AdamW(parameters, lr=0.003, weight_decay=0.01)


def training_loss(logits, targets, minority):
    losses = torch.nn.functional.cross_entropy(logits, targets, reduction="none")
    minority_count = minority.sum()
    majority_count = minority.numel() - minority_count

    minority_loss = (losses * minority).sum() / minority_count.clamp_min(1)
    majority_loss = (losses * ~minority).sum() / majority_count.clamp_min(1)

    # Adjust the group weights using this batch's losses without backpropagating
    # through the weights. Bound the adjustment to limit minibatch noise.
    loss_gap = (minority_loss - majority_loss).detach()
    minority_weight = 0.55 + 0.10 * torch.tanh(loss_gap / 0.25)
    majority_weight = 1.0 - minority_weight
    total_weight = (
        minority_weight * (minority_count > 0)
        + majority_weight * (majority_count > 0)
    )
    weighted_loss = minority_weight * minority_loss + majority_weight * majority_loss
    return weighted_loss / total_weight


def validation_score(correct, minority):
    """Official macro-group accuracy. Preserve this measurement when tuning."""
    return (
        correct[~minority].float().mean().item()
        + correct[minority].float().mean().item()
    ) / 2
