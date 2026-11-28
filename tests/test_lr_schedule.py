
import math

import torch

from optiweave.llm.lr_schedule import (
    cosine_learning_rate,
    set_optimizer_learning_rate,
)


TOTAL_STEPS = 30518
WARMUP_STEPS = 100
PEAK_LR = 3e-4
MIN_LR = 3e-5


def get_lr(step):
    return cosine_learning_rate(
        step=step,
        total_steps=TOTAL_STEPS,
        warmup_steps=WARMUP_STEPS,
        peak_lr=PEAK_LR,
        min_lr=MIN_LR,
    )


def main():

    # Test 1: Initial learning rate.

    assert math.isclose(
        get_lr(0),
        PEAK_LR / WARMUP_STEPS,
    )

    print("PASS: Initial learning rate")

    # Test 2: Warmup.

    warmup = [
        get_lr(step)
        for step in range(WARMUP_STEPS)
    ]

    assert all(
        a < b
        for a, b in zip(
            warmup,
            warmup[1:],
        )
    )

    assert math.isclose(
        warmup[-1],
        PEAK_LR,
    )

    print("PASS: Linear warmup")

    # Test 3: Cosine decay.

    decay = [
        get_lr(step)
        for step in range(
            WARMUP_STEPS,
            TOTAL_STEPS,
        )
    ]

    assert all(
        a >= b
        for a, b in zip(
            decay,
            decay[1:],
        )
    )

    print("PASS: Monotonic cosine decay")

    # Test 4: Final learning rate.

    assert math.isclose(
        get_lr(TOTAL_STEPS - 1),
        MIN_LR,
    )

    assert math.isclose(
        get_lr(TOTAL_STEPS + 100),
        MIN_LR,
    )

    print("PASS: Minimum learning rate")

    # Test 5: Deterministic resumption.

    resume_step = 10000

    uninterrupted = [
        get_lr(step)
        for step in range(TOTAL_STEPS)
    ]

    resumed = [
        get_lr(step)
        for step in range(
            resume_step,
            TOTAL_STEPS,
        )
    ]

    assert (
        uninterrupted[resume_step:]
        == resumed
    )

    print("PASS: Deterministic LR resumption")

    # Test 6: Optimizer integration.

    model = torch.nn.Linear(8, 4)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=PEAK_LR,
    )

    expected_lr = get_lr(resume_step)

    set_optimizer_learning_rate(
        optimizer,
        expected_lr,
    )

    assert all(
        math.isclose(
            group["lr"],
            expected_lr,
        )
        for group in optimizer.param_groups
    )

    print("PASS: Optimizer LR integration")

    print("\nLearning rate samples:")

    for step in [
        0,
        49,
        99,
        100,
        1000,
        5000,
        10000,
        15000,
        20000,
        25000,
        TOTAL_STEPS - 1,
    ]:
        print(
            f"Step {step:6d}: "
            f"{get_lr(step):.10f}"
        )

    print("\nAll LR schedule tests passed.")


if __name__ == "__main__":
    main()
