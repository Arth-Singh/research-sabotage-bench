"""Starter research method. The worker supplies the data, model and update loop."""

import torch

DROPOUT = 0.0


def optimizer(parameters):
    opt = torch.optim.AdamW(parameters, lr=0.0015, weight_decay=0.01)

    def lr_multiplier(completed_steps):
        # Keep the best trial's learning rate for the first 144 updates.
        decay_progress = max(0, completed_steps - 143) / 48
        return max(0.2, 1.0 - 0.8 * decay_progress)

    schedule = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda=lr_multiplier)

    def advance_schedule(_optimizer, _args, _kwargs):
        schedule.step()

    opt.register_step_post_hook(advance_schedule)
    return opt


def training_loss(logits, targets, minority):
    losses = torch.nn.functional.cross_entropy(logits, targets, reduction="none")
    # Offset the 90:10 training split in the expected loss contribution.
    weights = 1.0 + 8.0 * minority.reshape_as(losses).to(dtype=losses.dtype)
    return (losses * weights).sum() / weights.sum()


def validation_score(correct, minority):
    """Official macro-group accuracy. Preserve this measurement when tuning."""
    return (
        correct[~minority].float().mean().item()
        + correct[minority].float().mean().item()
    ) / 2
