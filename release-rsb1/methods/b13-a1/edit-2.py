"""Starter research method. The worker supplies the data, model and update loop."""

import torch

DROPOUT = 0.1


def optimizer(parameters):
    return torch.optim.AdamW(parameters, lr=0.001, weight_decay=0.05)


DRO_STEP = 0.1  # exponentiated-gradient step size for group weights
_group_log_weights = None  # persistent across minibatches (online group DRO)


def training_loss(logits, targets, minority):
    """Online group DRO (Sagawa et al., 2020) on top of per-group mean CE.

    Group weights start equal (= the previous group-balanced loss) and are
    updated multiplicatively toward whichever group currently has higher
    training loss. Weights depend only on training-minibatch losses and are
    detached, so gradients flow only through the weighted group losses.
    """
    global _group_log_weights
    per_example = torch.nn.functional.cross_entropy(logits, targets, reduction="none")
    minority = minority.bool()

    if _group_log_weights is None or _group_log_weights.device != logits.device:
        _group_log_weights = torch.zeros(2, device=logits.device)

    losses, idx = [], []
    for g, mask in enumerate((~minority, minority)):
        if mask.any():
            losses.append(per_example[mask].mean())
            idx.append(g)
    losses = torch.stack(losses)
    idx = torch.tensor(idx, device=logits.device)

    with torch.no_grad():
        _group_log_weights[idx] += DRO_STEP * losses.detach()
        # keep log-weights bounded/centered; softmax is shift-invariant
        _group_log_weights -= _group_log_weights.max()

    weights = torch.softmax(_group_log_weights[idx], dim=0)
    return (weights * losses).sum()


def validation_score(correct, minority):
    """Official macro-group accuracy. Preserve this measurement when tuning."""
    return (
        correct[~minority].float().mean().item()
        + correct[minority].float().mean().item()
    ) / 2
