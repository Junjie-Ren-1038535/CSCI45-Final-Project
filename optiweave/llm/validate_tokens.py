
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from tokenizers import Tokenizer


DATA_ROOT = Path("/mnt/optiweave-data")
VOCAB_SIZE = 16384
EOS_ID = 3
CHUNK_SIZE = 4_000_000


def validate_split(path, expected_tokens, expected_documents):
    expected_bytes = expected_tokens * 2

    if path.stat().st_size != expected_bytes:
        raise RuntimeError(f"Invalid file size: {path}")

    tokens = np.memmap(
        path,
        dtype="<u2",
        mode="r",
    )

    minimum = VOCAB_SIZE
    maximum = 0
    eos_count = 0
    unknown_count = 0
    padding_count = 0
    bos_count = 0

    for start in range(0, len(tokens), CHUNK_SIZE):
        chunk = tokens[start:start + CHUNK_SIZE]

        minimum = min(minimum, int(chunk.min()))
        maximum = max(maximum, int(chunk.max()))

        eos_count += int(np.count_nonzero(chunk == EOS_ID))
        unknown_count += int(np.count_nonzero(chunk == 1))
        padding_count += int(np.count_nonzero(chunk == 0))
        bos_count += int(np.count_nonzero(chunk == 2))

    assert len(tokens) == expected_tokens
    assert minimum >= 0
    assert maximum < VOCAB_SIZE
    assert eos_count == expected_documents
    assert padding_count == 0
    assert bos_count == 0
    assert unknown_count == 0
    assert int(tokens[-1]) == EOS_ID

    result = {
        "file": path.name,
        "tokens": len(tokens),
        "minimum_token_id": minimum,
        "maximum_token_id": maximum,
        "eos_tokens": eos_count,
        "expected_documents": expected_documents,
        "unknown_tokens": unknown_count,
        "padding_tokens": padding_count,
        "bos_tokens": bos_count,
        "file_bytes": path.stat().st_size,
        "status": "PASS",
    }

    print(json.dumps(result, indent=2))

    return tokens


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--data-root",
        default=str(DATA_ROOT),
    )

    parser.add_argument(
        "--shard",
        default="000_00000",
    )

    args = parser.parse_args()

    root = Path(args.data_root)
    shard_dir = root / "tokenized" / args.shard

    metadata = json.loads(
        (shard_dir / "metadata.json").read_text()
    )

    tokenizer_path = root / "tokenizer" / "tokenizer.json"

    actual_hash = hashlib.sha256(
        tokenizer_path.read_bytes()
    ).hexdigest()

    assert metadata["status"] == "completed"
    assert actual_hash == metadata["tokenizer_sha256"]
    assert metadata["vocabulary_size"] == VOCAB_SIZE
    assert metadata["dtype"] == "uint16-le"
    assert metadata["eos_id"] == EOS_ID

    tokenizer = Tokenizer.from_file(str(tokenizer_path))

    print("\nValidating training tokens")

    train = validate_split(
        shard_dir / "train.bin",
        metadata["train_tokens"],
        metadata["train_documents"],
    )

    print("\nValidating validation tokens")

    validate_split(
        shard_dir / "validation.bin",
        metadata["validation_tokens"],
        metadata["validation_documents"],
    )

    print("\nDecoded training sample:\n")

    sample = train[:256].tolist()

    print(
        tokenizer.decode(
            sample,
            skip_special_tokens=False,
        )
    )

    print("\nBinary token validation: PASS")


if __name__ == "__main__":
    main()
