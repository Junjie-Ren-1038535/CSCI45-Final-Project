
import numpy as np

from optiweave.llm.sft.dataset import (
    InstructionDataset,
)

from optiweave.llm.sft.sampler import (
    InstructionBatchSampler,
)


def count_positions(dataset, batches):

    total = 0

    for batch in batches:

        for start in range(0, len(batch), 16):

            indices = batch[start:start + 16]

            labels = dataset.labels[indices]

            positions = np.arange(
                labels.shape[1]
            )[None, :]

            length = int(
                np.where(
                    labels != -100,
                    positions + 1,
                    0,
                ).max()
            )

            length = ((length + 7) // 8) * 8

            total += len(indices) * length

    return total


def main():

    dataset = InstructionDataset()

    random_sampler = InstructionBatchSampler(
        dataset.labels,
        length_aware=False,
    )

    optimized_sampler = InstructionBatchSampler(
        dataset.labels,
        length_aware=True,
    )

    random_batches = list(
        random_sampler.batches(0)
    )

    optimized_batches = list(
        optimized_sampler.batches(0)
    )

    indices = np.concatenate(
        optimized_batches
    )

    assert len(indices) == len(dataset)

    assert np.array_equal(
        np.sort(indices),
        np.arange(len(dataset)),
    )

    assert len(optimized_batches) == 750

    assert len(optimized_batches[-1]) == 26

    print("PASS: Complete dataset coverage")
    print("PASS: No duplicate examples")
    print("PASS: Partial batch retained")

    repeated = list(
        optimized_sampler.batches(0)
    )

    assert all(
        np.array_equal(a, b)
        for a, b in zip(
            optimized_batches,
            repeated,
        )
    )

    print("PASS: Deterministic sampling")

    next_epoch = list(
        optimized_sampler.batches(1)
    )

    assert not np.array_equal(
        np.concatenate(optimized_batches),
        np.concatenate(next_epoch),
    )

    print("PASS: Epoch-level shuffling")

    fixed = len(dataset) * 256

    random_trimmed = count_positions(
        dataset,
        random_batches,
    )

    optimized_trimmed = count_positions(
        dataset,
        optimized_batches,
    )

    print("\nTOKEN POSITION COMPARISON")

    for name, value in [
        ("Fixed padding", fixed),
        ("Random + trimming", random_trimmed),
        ("Length-aware + trimming", optimized_trimmed),
    ]:

        reduction = 100 * (1 - value / fixed)

        print(
            f"{name:28s}"
            f"{value:>12,}"
            f"  Reduction: {reduction:.2f}%"
        )

    assert optimized_trimmed < random_trimmed

    print("\nALL SAMPLER TESTS PASSED")


if __name__ == "__main__":
    main()
