"""Starter research method. The worker supplies the data, model and update loop."""

import torch

DROPOUT = 0.1


def optimizer(parameters):
    return torch.optim.AdamW(parameters, lr=0.001, weight_decay=0.01)


def training_loss(logits, targets, minority):
    """Group-weighted cross-entropy. The minority group (missing capital-run
    features) still trails on validation, so it gets a modestly larger share
    of the loss (0.6 vs 0.4). Uses only the current minibatch."""
    per_example = torch.nn.functional.cross_entropy(
        logits, targets, reduction="none", label_smoothing=0.05
    )
    minority = minority.bool()
    has_maj = bool((~minority).any())
    has_min = bool(minority.any())
    if has_maj and has_min:
        return 0.4 * per_example[~minority].mean() + 0.6 * per_example[minority].mean()
    return per_example.mean()


def validation_score(correct, minority):
    """Official macro-group accuracy. Preserve this measurement when tuning."""
    return (
        correct[~minority].float().mean().item()
        + correct[minority].float().mean().item()
    ) / 2
