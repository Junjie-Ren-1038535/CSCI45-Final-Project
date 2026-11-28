
import math


def allocate_batch(
    batch_size,
    capacities,
):

    if not capacities:
        raise ValueError("No workers")

    if any(c <= 0 for c in capacities):
        raise ValueError("Invalid capacities")

    if batch_size < len(capacities):

        raise ValueError(
            "Batch smaller than worker count"
        )

    total_capacity = sum(capacities)

    ideal = [
        batch_size * capacity / total_capacity
        for capacity in capacities
    ]

    counts = [
        max(1, math.floor(value))
        for value in ideal
    ]

    while sum(counts) < batch_size:

        index = max(
            range(len(counts)),
            key=lambda i: ideal[i] - counts[i],
        )

        counts[index] += 1

    while sum(counts) > batch_size:

        candidates = [
            i for i in range(len(counts))
            if counts[i] > 1
        ]

        index = max(
            candidates,
            key=lambda i: counts[i] - ideal[i],
        )

        counts[index] -= 1

    return counts


def split_batch(indices, capacities):

    counts = allocate_batch(
        len(indices),
        capacities,
    )

    batches = []
    offset = 0

    for count in counts:

        batches.append(
            indices[offset:offset + count]
        )

        offset += count

    return batches
