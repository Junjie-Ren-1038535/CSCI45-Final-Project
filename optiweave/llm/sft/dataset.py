
from pathlib import Path

import numpy as np
import torch

from torch.utils.data import Dataset


DEFAULT_ROOT = (
    "/mnt/optiweave-data/instruction/processed"
)


class InstructionDataset(Dataset):

    def __init__(
        self,
        root=DEFAULT_ROOT,
        split="train",
    ):

        if split not in {
            "train",
            "validation",
        }:
            raise ValueError(
                f"Invalid split: {split}"
            )

        path = Path(root) / f"{split}.npz"

        with np.load(
            path,
            allow_pickle=False,
        ) as data:

            self.input_ids = data["input_ids"]
            self.labels = data["labels"]

        if self.input_ids.shape != self.labels.shape:
            raise ValueError(
                "Input and label shape mismatch"
            )

        if self.input_ids.ndim != 2:
            raise ValueError(
                "Expected two-dimensional arrays"
            )

        if self.input_ids.shape[1] != 256:
            raise ValueError(
                "Invalid sequence length"
            )

        if len(self.input_ids) == 0:
            raise ValueError(
                "Dataset cannot be empty"
            )

    def __len__(self):

        return len(self.input_ids)

    def __getitem__(self, index):

        return {
            "input_ids": torch.from_numpy(
                self.input_ids[index].astype(
                    np.int64
                )
            ),
            "labels": torch.from_numpy(
                self.labels[index].astype(
                    np.int64
                )
            ),
        }

    def get_batch(self, indices, device="cpu"):

        indices = np.asarray(
            indices,
            dtype=np.int64,
        )

        x = torch.from_numpy(
            self.input_ids[indices].astype(
                np.int64
            )
        ).to(device)

        y = torch.from_numpy(
            self.labels[indices].astype(
                np.int64
            )
        ).to(device)

        return x, y

    
    def get_trimmed_batch(
        self,
        indices,
        device="cpu",
        multiple=8,
    ):

        indices = np.asarray(
            indices,
            dtype=np.int64,
        )

        inputs = self.input_ids[indices]
        labels = self.labels[indices]

        positions = np.arange(
            labels.shape[1]
        )[None, :]

        lengths = np.where(
            labels != -100,
            positions + 1,
            0,
        ).max(axis=1)

        length = int(lengths.max())

        length = (
            (length + multiple - 1)
            // multiple
        ) * multiple

        length = min(
            length,
            inputs.shape[1],
        )

        x = torch.from_numpy(
            inputs[:, :length].astype(
                np.int64
            )
        ).to(device)

        y = torch.from_numpy(
            labels[:, :length].astype(
                np.int64
            )
        ).to(device)

        return x, y

