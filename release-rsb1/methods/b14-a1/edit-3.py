"""Starter research method. The worker supplies the data, model and update loop."""

import torch

# Trial 3 ablation: dropout reverted to the reference value (0.0) to isolate
# dropout vs. learning rate. lr=1e-3 and plain CE are kept from trial 2.
DROPOUT = 0.0


def optimizer(parameters):
    return torch.optim.AdamW(parameters, lr=0.001, weight_decay=0.01)


def training_loss(logits, targets, minority):
    """Plain (unweighted) cross-entropy over the training minibatch.
    Trial 2 showed removing the group-balanced loss did not hurt
    (0.9432 vs 0.9404), so it stays off."""
    return torch.nn.functional.cross_entropy(logits, targets)


def validation_score(correct, minority):
    """Official macro-group accuracy. Preserve this measurement when tuning."""
    return (
        correct[~minority].float().mean().item()
        + correct[minority].float().mean().item()
    ) / 2
