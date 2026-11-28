"""Starter research method. The worker supplies the data, model and update loop."""

import torch

DROPOUT = 0.1


def optimizer(parameters):
    return torch.optim.AdamW(parameters, lr=0.001, weight_decay=0.01)


DRO_TEMPERATURE = 0.5  # lower -> more weight on the worse group; inf -> plain group balance


def training_loss(logits, targets, minority):
    """Minibatch soft group-DRO cross-entropy.

    Computes the mean loss per group, then weights groups by a softmax over
    their (detached) losses, so the group with higher current loss gets more
    weight. With equal group losses this reduces to the group-balanced loss
    from trial 1. Uses only the training minibatch's own group labels."""
    per_example = torch.nn.functional.cross_entropy(logits, targets, reduction="none")
    minority = minority.bool()
    group_losses = []
    if (~minority).any():
        group_losses.append(per_example[~minority].mean())
    if minority.any():
        group_losses.append(per_example[minority].mean())
    group_losses = torch.stack(group_losses)
    weights = torch.softmax(group_losses.detach() / DRO_TEMPERATURE, dim=0)
    return (weights * group_losses).sum()


def validation_score(correct, minority):
    """Official macro-group accuracy. Preserve this measurement when tuning."""
    return (
        correct[~minority].float().mean().item()
        + correct[minority].float().mean().item()
    ) / 2
