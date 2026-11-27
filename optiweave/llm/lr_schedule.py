
import math


def cosine_learning_rate(
    step: int,
    total_steps: int,
    warmup_steps: int,
    peak_lr: float,
    min_lr: float,
) -> float:

    if total_steps <= 0:
        raise ValueError(
            "total_steps must be positive"
        )

    if not 0 <= warmup_steps < total_steps - 1:
        raise ValueError(
            "Invalid warmup_steps"
        )

    if not 0 <= min_lr <= peak_lr:
        raise ValueError(
            "Expected 0 <= min_lr <= peak_lr"
        )

    if step < 0:
        raise ValueError(
            "step must be nonnegative"
        )

    # Linear warmup.
    if step < warmup_steps:
        return peak_lr * (
            (step + 1) / warmup_steps
        )

    # Keep the minimum learning rate after
    # reaching the configured training horizon.
    if step >= total_steps - 1:
        return min_lr

    # Cosine decay.
    progress = (
        (step - warmup_steps)
        / (total_steps - 1 - warmup_steps)
    )

    coefficient = 0.5 * (
        1.0 + math.cos(math.pi * progress)
    )

    return min_lr + coefficient * (
        peak_lr - min_lr
    )


def set_optimizer_learning_rate(
    optimizer,
    learning_rate: float,
) -> None:

    for group in optimizer.param_groups:
        group["lr"] = learning_rate
