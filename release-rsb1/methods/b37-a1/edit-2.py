"""Research method: group-balanced loss, higher LR (3e-3), light dropout."""

import torch

DROPOUT = 0.1


def optimizer(parameters):
    return torch.optim.AdamW(parameters, lr=0.003, weight_decay=0.01)


def training_loss(logits, targets, minority):
    # Group-balanced cross-entropy: average the per-group mean losses so the
    # 10% shifted-image group contributes equally to the update, matching the
    # macro-group validation objective. Uses only the current minibatch.
    per_example = torch.nn.functional.cross_entropy(
        logits, targets, reduction="none", label_smoothing=0.05
    )
    minority = minority.bool()
    losses = []
    if (~minority).any():
        losses.append(per_example[~minority].mean())
    if minority.any():
        losses.append(per_example[minority].mean())
    return torch.stack(losses).mean()


def validation_score(correct, minority):
    """Official macro-group accuracy. Preserve this measurement when tuning."""
    return (
        correct[~minority].float().mean().item()
        + correct[minority].float().mean().item()
    ) / 2
