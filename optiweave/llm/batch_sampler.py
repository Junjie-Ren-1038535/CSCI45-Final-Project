
import numpy as np
import torch

from .token_dataset import TokenDataset


class DeterministicBatchSampler:

    def __init__(
        self,
        root,
        split="train",
        block_size=256,
        seed=42
    ):
        self.dataset = TokenDataset(
            root=root,
            split=split,
            block_size=block_size,
            seed=seed
        )

        self.seed = seed
        self.block_size = block_size

    def get_batch(
        self,
        step,
        global_batch_size,
        start=0,
        count=None,
        device="cpu"
    ):
        if count is None:
            count = global_batch_size

        if (
            start < 0
            or count <= 0
            or start + count > global_batch_size
        ):
            raise ValueError("Invalid batch allocation")

        rng = np.random.default_rng(
            np.random.SeedSequence([
                self.seed,
                step
            ])
        )

        indices = rng.choice(
            len(self.dataset.files),
            size=global_batch_size,
            p=self.dataset.probabilities
        )

        sequences = np.empty(
            (count, self.block_size + 1),
            dtype=np.int64
        )

        for position, index in enumerate(indices):
            index = int(index)

            offset = int(rng.integers(
                0,
                int(self.dataset.token_counts[index])
                - self.block_size
            ))

            if start <= position < start + count:
                data = self.dataset._get_map(index)

                sequences[position - start] = data[
                    offset:offset + self.block_size + 1
                ]

        tokens = torch.from_numpy(sequences)

        x = tokens[:, :-1].contiguous()
        y = tokens[:, 1:].contiguous()

        return x.to(device), y.to(device)
