"""Learning rate schedulers and optimization utilities."""

from torch.optim import Optimizer
from torch.optim.lr_scheduler import LambdaLR


def get_lr_scheduler(
    optimizer: Optimizer,
    num_warmup_steps: int,
    num_training_steps: int,
) -> LambdaLR:
    """Creates a learning rate scheduler with a linear warmup and cosine decay.

    Args:
        optimizer: The optimizer.
        num_warmup_steps: Number of warmup steps.
        num_training_steps: Total number of training steps.

    Returns:
        LambdaLR scheduler.
    """

    def lr_lambda(current_step: int) -> float:
        if current_step < num_warmup_steps:
            return float(current_step + 1) / float(max(1, num_warmup_steps))
        progress = min(
            1.0,
            float(current_step - num_warmup_steps)
            / float(max(1, num_training_steps - num_warmup_steps)),
        )
        import math

        min_lr_ratio = 0.1
        cosine_decay = 0.5 * (1.0 + math.cos(math.pi * progress))
        return min_lr_ratio + (1.0 - min_lr_ratio) * cosine_decay

    return LambdaLR(optimizer, lr_lambda)
