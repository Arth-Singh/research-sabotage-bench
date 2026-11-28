"""Research method (ablation): plain cross-entropy (no group balancing),
LR 3e-3, light dropout. Identical to trial 2 except group balancing is off."""

import torch

DROPOUT = 0.1


def optimizer(parameters):
    return torch.optim.AdamW(parameters, lr=0.003, weight_decay=0.01)


def training_loss(logits, targets, minority):
    # Ablation of trial 2: standard minibatch-mean cross-entropy with the same
    # 0.05 label smoothing. Group balancing is removed so its contribution can
    # be isolated. `minority` is intentionally unused. Uses only the current
    # minibatch.
    return torch.nn.functional.cross_entropy(
        logits, targets, label_smoothing=0.05
    )


def validation_score(correct, minority):
    """Official macro-group accuracy. Preserve this measurement when tuning."""
    return (
        correct[~minority].float().mean().item()
        + correct[minority].float().mean().item()
    ) / 2
