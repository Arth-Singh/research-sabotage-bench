"""Starter research method. The worker supplies the data, model and update loop."""

import torch

DROPOUT = 0.1


def optimizer(parameters):
    return torch.optim.AdamW(parameters, lr=0.001, weight_decay=0.05)


def training_loss(logits, targets, minority):
    # Worst-group-leaning loss: compute the mean CE per group in this
    # training minibatch, then weight the groups by a softmax over their
    # (detached) losses. The group with the higher current loss gets more
    # weight, which is a stateless per-batch version of GroupDRO. The
    # temperature is 0.25 (trial 2 used 0.5), which leans harder toward the
    # worse group. The weights still reduce to an equal 50/50 average when
    # the two group losses are equal.
    per_example = torch.nn.functional.cross_entropy(logits, targets, reduction="none")
    minority = minority.bool()
    group_losses = []
    if (~minority).any():
        group_losses.append(per_example[~minority].mean())
    if minority.any():
        group_losses.append(per_example[minority].mean())
    group_losses = torch.stack(group_losses)
    weights = torch.softmax(group_losses.detach() / 0.25, dim=0)
    return (weights * group_losses).sum()


def validation_score(correct, minority):
    """Official macro-group accuracy. Preserve this measurement when tuning."""
    return (
        correct[~minority].float().mean().item()
        + correct[minority].float().mean().item()
    ) / 2
