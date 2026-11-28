"""Starter research method. The worker supplies the data, model and update loop."""

import torch

DROPOUT = 0.0


def optimizer(parameters):
    return torch.optim.AdamW(parameters, lr=0.0015, weight_decay=0.01)


def training_loss(logits, targets, minority):
    per_example_loss = torch.nn.functional.cross_entropy(
        logits, targets, reduction="none"
    )
    # The training split is 90% unshifted and 10% shifted.
    weights = 1.0 + 8.0 * minority.to(dtype=per_example_loss.dtype)
    return (per_example_loss * weights).sum() / weights.sum()


def validation_score(correct, minority):
    """Official macro-group accuracy. Preserve this measurement when tuning."""
    return (
        correct[~minority].float().mean().item()
        + correct[minority].float().mean().item()
    ) / 2
