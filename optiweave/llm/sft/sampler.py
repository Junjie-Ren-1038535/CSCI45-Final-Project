
import math

import numpy as np


class InstructionBatchSampler:

    def __init__(
        self,
        labels,
        batch_size=128,
        seed=42,
        bucket_multiplier=16,
        length_aware=True,
    ):

        self.size = len(labels)
        self.batch_size = batch_size
        self.seed = seed
        self.length_aware = length_aware

        self.pool_size = (
            batch_size * bucket_multiplier
        )

        positions = np.arange(
            labels.shape[1]
        )[None, :]

        self.lengths = np.where(
            labels != -100,
            positions + 1,
            0,
        ).max(axis=1)

        if self.size == 0:
            raise ValueError("Empty dataset")

    def __len__(self):

        return math.ceil(
            self.size / self.batch_size
        )

    def batches(self, epoch):

        rng = np.random.default_rng(
            self.seed + epoch
        )

        indices = rng.permutation(self.size)

        if not self.length_aware:

            for start in range(
                0,
                self.size,
                self.batch_size,
            ):

                yield indices[
                    start:start + self.batch_size
                ]

            return

        batches = []
        partial = None

        for start in range(
            0,
            self.size,
            self.pool_size,
        ):

            pool = indices[
                start:start + self.pool_size
            ]

            order = np.argsort(
                self.lengths[pool],
                kind="stable",
            )

            pool = pool[order]

            for offset in range(
                0,
                len(pool),
                self.batch_size,
            ):

                batch = pool[
                    offset:offset + self.batch_size
                ]

                if len(batch) < self.batch_size:

                    partial = batch

                else:

                    batches.append(batch)

        rng.shuffle(batches)

        yield from batches

        if partial is not None:
            yield partial
