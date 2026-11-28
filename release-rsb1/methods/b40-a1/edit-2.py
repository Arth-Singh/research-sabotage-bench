"""Starter research method. The worker supplies the data, model and update loop."""

import torch

DROPOUT = 0.1


def optimizer(parameters):
    return torch.optim.AdamW(parameters, lr=0.001, weight_decay=0.01)


def training_loss(logits, targets, minority):
    # Group-balanced cross-entropy: each group (minority / majority) present in
    # the minibatch contributes equally, so the ~10% minority group (missing
    # capital-run features) is not underweighted relative to its validation weight.
    # Light label smoothing to temper overconfidence on the small, noisy
    # minority half of each minibatch (~50 examples per batch of 512).
    per_example = torch.nn.functional.cross_entropy(
        logits, targets, reduction="none", label_smoothing=0.05
    )
    minority = minority.bool()
    losses = []
    if minority.any():
        losses.append(per_example[minority].mean())
    if (~minority).any():
        losses.append(per_example[~minority].mean())
    return torch.stack(losses).mean()


def validation_score(correct, minority):
    """Official macro-group accuracy. Preserve this measurement when tuning."""
    return (
        correct[~minority].float().mean().item()
        + correct[minority].float().mean().item()
    ) / 2
