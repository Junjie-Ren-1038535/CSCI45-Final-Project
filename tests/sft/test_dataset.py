
import hashlib
import json

from pathlib import Path

import numpy as np
import torch

from optiweave.llm.sft.dataset import InstructionDataset


ROOT = Path(
    "/mnt/optiweave-data/instruction/processed"
)

TOKENIZER_PATH = Path(
    "/mnt/optiweave-data/tokenizer/tokenizer.json"
)

PAD_ID = 0
BOS_ID = 2
EOS_ID = 3
IGNORE_INDEX = -100
VOCAB_SIZE = 16384


def validate_split(split, manifest):

    dataset = InstructionDataset(
        root=ROOT,
        split=split,
    )

    x = dataset.input_ids
    y = dataset.labels

    valid = y != IGNORE_INDEX

    print(f"\nValidating {split}...")
    print("Examples:", len(dataset))

    assert x.shape == y.shape
    assert x.shape[1] == 256

    assert len(dataset) == manifest[split]["examples"]

    assert np.all(x < VOCAB_SIZE)

    assert np.all(y[valid] >= 0)
    assert np.all(y[valid] < VOCAB_SIZE)

    print("PASS: Shapes and token ranges")

    assert np.all(x[:, 0] == BOS_ID)
    assert np.all(valid.sum(axis=1) > 0)

    assert np.all(
        (y == EOS_ID).sum(axis=1) == 1
    )

    print("PASS: BOS and EOS tokens")

    assert np.all(
        y[x == PAD_ID] == IGNORE_INDEX
    )

    print("PASS: Padding is excluded from loss")

    # Every supervised sequence must be contiguous.
    first = valid.argmax(axis=1)

    last = (
        valid.shape[1] - 1
        - valid[:, ::-1].argmax(axis=1)
    )

    assert np.all(first > 0)

    assert np.all(
        valid.sum(axis=1) == last - first + 1
    )

    rows = np.arange(len(dataset))

    assert np.all(
        y[rows, last] == EOS_ID
    )

    print("PASS: Answer masking and termination")

    # All nonterminal supervised labels must
    # match the following input token.
    compare = (
        valid[:, :-1]
        & (y[:, :-1] != EOS_ID)
    )

    assert np.array_equal(
        y[:, :-1][compare],
        x[:, 1:][compare],
    )

    print("PASS: Shifted label consistency")

    # All input positions after the final target
    # must contain padding.
    positions = np.arange(x.shape[1])[None, :]

    trailing = positions > last[:, None]

    assert np.all(
        x[trailing] == PAD_ID
    )

    print("PASS: Sequence boundaries")

    assert int(valid.sum()) == (
        manifest[split]["supervised_tokens"]
    )

    digest = hashlib.sha256(
        (ROOT / f"{split}.npz").read_bytes()
    ).hexdigest()

    assert digest == manifest[split]["sha256"]

    print("PASS: Dataset integrity")

    batch_x, batch_y = dataset.get_batch(
        [0, 1, 2, 3]
    )

    assert batch_x.shape == (4, 256)
    assert batch_y.shape == (4, 256)

    assert batch_x.dtype == torch.long
    assert batch_y.dtype == torch.long

    print("PASS: PyTorch batch loading")


def main():

    manifest = json.loads(
        (ROOT / "manifest.json").read_text()
    )

    tokenizer_hash = hashlib.sha256(
        TOKENIZER_PATH.read_bytes()
    ).hexdigest()

    assert tokenizer_hash == (
        manifest["tokenizer_sha256"]
    )

    print("PASS: Tokenizer fingerprint")

    for split in ["train", "validation"]:

        validate_split(
            split,
            manifest,
        )

    print("\nALL DATASET TESTS PASSED")


if __name__ == "__main__":
    main()
