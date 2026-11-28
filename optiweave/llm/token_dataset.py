
from pathlib import Path

import numpy as np
import torch


class TokenDataset:

    def __init__(
        self,
        root,
        split="train",
        block_size=256,
        seed=42
    ):
        if split not in {"train", "validation"}:
            raise ValueError("Invalid dataset split")

        if block_size <= 0:
            raise ValueError("Invalid block size")

        self.root = Path(root)
        self.split = split
        self.block_size = block_size
        self.rng = np.random.default_rng(seed)

        self.files = []
        self.token_counts = []
        self.maps = {}

        for path in sorted(
            self.root.rglob(f"{split}.bin")
        ):
            size = path.stat().st_size

            if size % 2 != 0:
                raise ValueError(
                    f"Invalid uint16 file: {path}"
                )

            count = size // 2

            if count > block_size:
                self.files.append(path)
                self.token_counts.append(count)

        if not self.files:
            raise RuntimeError(
                f"No usable {split} files in "
                f"{self.root}"
            )

        self.token_counts = np.asarray(
            self.token_counts,
            dtype=np.int64
        )

        self.total_tokens = int(
            self.token_counts.sum()
        )

        valid_positions = (
            self.token_counts - self.block_size
        )

        self.probabilities = (
            valid_positions / valid_positions.sum()
        )

    def _get_map(self, index):
        if index not in self.maps:
            self.maps[index] = np.memmap(
                self.files[index],
                dtype="<u2",
                mode="r"
            )

        return self.maps[index]

    def get_batch(self, batch_size, device="cpu"):
        if batch_size <= 0:
            raise ValueError("Invalid batch size")

        sequences = np.empty(
            (batch_size, self.block_size + 1),
            dtype=np.int64
        )

        indices = self.rng.choice(
            len(self.files),
            size=batch_size,
            p=self.probabilities
        )

        for row, index in enumerate(indices):
            index = int(index)

            data = self._get_map(index)

            start = int(self.rng.integers(
                0,
                len(data) - self.block_size
            ))

            sequences[row] = data[
                start:start + self.block_size + 1
            ]

        tokens = torch.from_numpy(sequences)

        x = tokens[:, :-1].contiguous()
        y = tokens[:, 1:].contiguous()

        return x.to(device), y.to(device)

    def summary(self):
        return {
            "split": self.split,
            "shards": len(self.files),
            "total_tokens": self.total_tokens,
            "block_size": self.block_size,
            "dtype": "uint16",
            "storage": "memory-mapped"
        }
