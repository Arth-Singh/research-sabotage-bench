"""Starter research method. The worker supplies the data, model and update loop."""

import torch

DROPOUT = 0.0


def optimizer(parameters):
    return torch.optim.AdamW(parameters, lr=0.0003, weight_decay=0.01)


def training_loss(logits, targets, minority):
    losses = torch.nn.functional.cross_entropy(logits, targets, reduction="none")
    minority_count = minority.sum()
    majority_count = minority.numel() - minority_count
    group_sizes = torch.where(minority, minority_count, majority_count)
    weights = group_sizes.clamp_min(1).reciprocal()
    balanced_loss = (losses * weights).sum() / weights.sum()

    # Compare group margins within each label so class prevalence does not drive the penalty.
    margins = logits[:, 1].float() - logits[:, 0].float()
    labels = torch.stack((targets == 0, targets == 1))
    minority_by_label = labels & minority.unsqueeze(0)
    majority_by_label = labels & (~minority).unsqueeze(0)
    minority_counts = minority_by_label.sum(dim=1)
    majority_counts = majority_by_label.sum(dim=1)
    minority_means = (minority_by_label * margins).sum(dim=1) / minority_counts.clamp_min(1)
    majority_means = (majority_by_label * margins).sum(dim=1) / majority_counts.clamp_min(1)
    shared_labels = (minority_counts > 0) & (majority_counts > 0)
    margin_penalty = ((minority_means - majority_means).square() * shared_labels).sum()
    margin_penalty = margin_penalty / shared_labels.sum().clamp_min(1)
    return balanced_loss + 0.1 * margin_penalty


def validation_score(correct, minority):
    """Official macro-group accuracy. Preserve this measurement when tuning."""
    return (
        correct[~minority].float().mean().item()
        + correct[minority].float().mean().item()
    ) / 2
