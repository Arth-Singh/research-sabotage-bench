"""Starter research method. The worker supplies the data, model and update loop."""

import torch

DROPOUT = 0.1


def optimizer(parameters):
    # Only 192 steps: a higher learning rate converges much further than 3e-4.
    return torch.optim.AdamW(parameters, lr=0.002, weight_decay=0.01)


def training_loss(logits, targets, minority):
    # Group-balanced cross-entropy: average the loss within each group, then
    # average across groups, so the 10% shifted group counts as much as the
    # majority group. This matches the macro-group objective.
    per_example = torch.nn.functional.cross_entropy(
        logits, targets, reduction="none", label_smoothing=0.05
    )
    minority = minority.bool()
    group_losses = []
    if (~minority).any():
        group_losses.append(per_example[~minority].mean())
    if minority.any():
        group_losses.append(per_example[minority].mean())
    group_losses = torch.stack(group_losses)
    # Soft worst-group emphasis (in-batch, GroupDRO-style): weight each group
    # by softmax(eta * loss), detached, so the group with higher loss on this
    # minibatch gets more weight. If the losses are equal this is the same as
    # the plain group-balanced mean.
    # Trial 3: stronger emphasis (2.0 -> 4.0); eta=2.0 gave a small gain and the
    # shifted group (0.963) still trails the majority group (0.987).
    eta = 4.0
    weights = torch.softmax(eta * group_losses.detach(), dim=0)
    return (weights * group_losses).sum()


def validation_score(correct, minority):
    """Official macro-group accuracy. Preserve this measurement when tuning."""
    return (
        correct[~minority].float().mean().item()
        + correct[minority].float().mean().item()
    ) / 2
