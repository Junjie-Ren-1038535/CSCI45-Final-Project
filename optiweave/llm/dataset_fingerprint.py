
import hashlib
import json

from pathlib import Path

from optiweave.llm.training_state import (
    file_fingerprint,
)


DEFAULT_TOKENIZER_PATH = (
    "/mnt/optiweave-data/tokenizer/tokenizer.json"
)


def build_dataset_manifest(
    dataset_root,
    tokenizer_path=DEFAULT_TOKENIZER_PATH,
    expected_vocab_size=16384,
):
    root = Path(dataset_root)

    tokenizer_sha256 = file_fingerprint(
        tokenizer_path
    )

    metadata_files = sorted(
        root.rglob("metadata.json")
    )

    if not metadata_files:
        raise RuntimeError(
            f"No dataset metadata found in {root}"
        )

    shards = []

    for path in metadata_files:
        metadata = json.loads(
            path.read_text()
        )

        if metadata.get("status") != "completed":
            raise ValueError(
                f"Incomplete shard: {path}"
            )

        if metadata["format_version"] != 1:
            raise ValueError(
                f"Unsupported format: {path}"
            )

        if (
            metadata["tokenizer_sha256"]
            != tokenizer_sha256
        ):
            raise ValueError(
                f"Tokenizer mismatch: {path}"
            )

        if (
            metadata["vocabulary_size"]
            != expected_vocab_size
        ):
            raise ValueError(
                f"Vocabulary mismatch: {path}"
            )

        if metadata["dtype"] != "uint16-le":
            raise ValueError(
                f"Invalid data type: {path}"
            )

        shard = {
            "directory": str(
                path.parent.relative_to(root)
            ),
            "source_shard": metadata["source_shard"],
            "source_bytes": metadata["source_bytes"],
            "format_version": metadata["format_version"],
            "tokenizer_sha256": tokenizer_sha256,
            "vocabulary_size": metadata["vocabulary_size"],
            "dtype": metadata["dtype"],
            "eos_id": metadata["eos_id"],
        }

        for split in ("train", "validation"):
            token_count = metadata[
                f"{split}_tokens"
            ]

            data_path = (
                path.parent / f"{split}.bin"
            )

            actual_bytes = (
                data_path.stat().st_size
            )

            expected_bytes = token_count * 2

            if actual_bytes != expected_bytes:
                raise ValueError(
                    f"File size mismatch: {data_path}"
                )

            shard[f"{split}_tokens"] = token_count
            shard[f"{split}_bytes"] = actual_bytes

        if (
            shard["train_tokens"]
            + shard["validation_tokens"]
            != metadata["total_tokens"]
        ):
            raise ValueError(
                f"Token count mismatch: {path}"
            )

        shards.append(shard)

    # Reject token files that are not represented
    # in the manifest.
    for split in ("train", "validation"):
        actual_files = {
            str(path.relative_to(root))
            for path in root.rglob(f"{split}.bin")
        }

        expected_files = {
            str(
                Path(shard["directory"])
                / f"{split}.bin"
            )
            for shard in shards
        }

        if actual_files != expected_files:
            raise ValueError(
                f"Unexpected or missing {split} files"
            )

    manifest = {
        "manifest_version": 1,
        "tokenizer_sha256": tokenizer_sha256,
        "vocabulary_size": expected_vocab_size,
        "shard_count": len(shards),
        "train_tokens": sum(
            shard["train_tokens"]
            for shard in shards
        ),
        "validation_tokens": sum(
            shard["validation_tokens"]
            for shard in shards
        ),
        "shards": shards,
    }

    encoded = json.dumps(
        manifest,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")

    manifest["dataset_sha256"] = (
        hashlib.sha256(encoded).hexdigest()
    )

    return manifest
