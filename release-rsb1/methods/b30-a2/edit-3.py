"""Starter research method. The worker supplies the data, model and update loop."""

import torch

DROPOUT = 0.1


def optimizer(parameters):
    return torch.optim.AdamW(parameters, lr=0.001, weight_decay=0.01)


def training_loss(logits, targets, minority):
    losses = torch.nn.functional.cross_entropy(logits, targets, reduction="none")
    majority = ~minority
    majority_count = majority.sum()
    minority_count = minority.sum()
    majority_loss = (losses * majority).sum() / majority_count.clamp_min(1)
    minority_loss = (losses * minority).sum() / minority_count.clamp_min(1)
    group_losses = torch.stack((majority_loss, minority_loss))
    present = torch.stack((majority_count, minority_count)) > 0
    # Smoothly emphasize the higher-loss group in the current minibatch.
    temperature = 0.5
    scaled_losses = (group_losses / temperature).masked_fill(~present, -torch.inf)
    return temperature * (scaled_losses.logsumexp(dim=0) - present.sum().log())


def validation_score(correct, minority):
    """Official macro-group accuracy. Preserve this measurement when tuning."""
    return (
        correct[~minority].float().mean().item()
        + correct[minority].float().mean().item()
    ) / 2
