
import argparse
import hashlib
import json
import os
import socket
import time
import uuid
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from tokenizers import Tokenizer

from optiweave.llm.dataset import document_split


DATA_ROOT = Path("/mnt/optiweave-data")
VOCAB_SIZE = 16384
EOS_ID = 3
TOKEN_DTYPE = np.dtype("<u2")
FORMAT_VERSION = 1


def load_manifest(data_root=DATA_ROOT):
    data_root = Path(data_root)

    manifest_path = (
        data_root / "manifests" / "fineweb_edu_100bt.json"
    )

    manifest = json.loads(manifest_path.read_text())

    return [
        shard
        for shard in manifest["shards"]
        if shard["status"] == "completed"
    ]


def tokenizer_hash(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def atomic_json_write(path, data):
    temporary = path.with_name(
        f"{path.name}.{uuid.uuid4().hex}.tmp"
    )

    try:
        with temporary.open("w") as file:
            json.dump(data, file, indent=2)
            file.flush()
            os.fsync(file.fileno())

        os.replace(temporary, path)

    finally:
        temporary.unlink(missing_ok=True)


def process_shard(
    shard,
    data_root=DATA_ROOT,
    batch_size=256,
    threads=4,
    overwrite=False,
):
    if batch_size < 1 or threads < 1:
        raise ValueError(
            "batch_size and threads must be positive"
        )

    os.environ["TOKENIZERS_PARALLELISM"] = "true"
    os.environ["RAYON_NUM_THREADS"] = str(threads)

    data_root = Path(data_root)

    source = data_root / "raw" / shard["filename"]
    tokenizer_path = (
        data_root / "tokenizer" / "tokenizer.json"
    )

    if source.stat().st_size != shard["size_bytes"]:
        raise RuntimeError(f"Invalid shard size: {source}")

    current_hash = tokenizer_hash(tokenizer_path)

    shard_name = source.stem

    output_dir = (
        data_root / "tokenized" / shard_name
    )

    output_dir.mkdir(parents=True, exist_ok=True)

    train_path = output_dir / "train.bin"
    validation_path = output_dir / "validation.bin"
    metadata_path = output_dir / "metadata.json"

    if metadata_path.exists() and not overwrite:
        metadata = json.loads(metadata_path.read_text())

        valid = (
            metadata.get("status") == "completed"
            and metadata.get("format_version")
            == FORMAT_VERSION
            and metadata.get("tokenizer_sha256")
            == current_hash
            and metadata.get("source_shard")
            == shard["filename"]
            and metadata.get("source_bytes")
            == shard["size_bytes"]
            and train_path.exists()
            and validation_path.exists()
            and train_path.stat().st_size
            == metadata["train_tokens"] * 2
            and validation_path.stat().st_size
            == metadata["validation_tokens"] * 2
        )

        if valid:
            return {
                **metadata,
                "cached": True,
            }

    tokenizer = Tokenizer.from_file(
        str(tokenizer_path)
    )

    if tokenizer.get_vocab_size() != VOCAB_SIZE:
        raise RuntimeError("Unexpected vocabulary size")

    if tokenizer.token_to_id("<eos>") != EOS_ID:
        raise RuntimeError("Unexpected EOS token ID")

    # Treat literal special-token strings in documents
    # as ordinary text.
    tokenizer.encode_special_tokens = True

    run_id = uuid.uuid4().hex

    temporary_train = (
        output_dir / f"train.{run_id}.tmp"
    )

    temporary_validation = (
        output_dir / f"validation.{run_id}.tmp"
    )

    metadata_path.unlink(missing_ok=True)

    train_documents = 0
    validation_documents = 0
    skipped_documents = 0

    train_tokens = 0
    validation_tokens = 0
    text_bytes = 0

    started = time.perf_counter()

    try:
        parquet = pq.ParquetFile(source)

        with (
            temporary_train.open("wb") as train_file,
            temporary_validation.open("wb")
            as validation_file,
        ):
            for batch in parquet.iter_batches(
                batch_size=batch_size,
                columns=["id", "text"],
            ):
                documents = []

                for document in batch.to_pylist():
                    text = document["text"]

                    if not text or not text.strip():
                        skipped_documents += 1
                        continue

                    documents.append(document)

                if not documents:
                    continue

                encodings = tokenizer.encode_batch(
                    [doc["text"] for doc in documents],
                    add_special_tokens=False,
                )

                train_buffer = []
                validation_buffer = []

                for document, encoding in zip(
                    documents, encodings
                ):
                    text = document["text"]

                    split = document_split(
                        document["id"],
                        text,
                    )

                    ids = encoding.ids

                    if ids and (
                        min(ids) < 0
                        or max(ids) >= VOCAB_SIZE
                    ):
                        raise RuntimeError(
                            "Token ID outside vocabulary"
                        )

                    ids.append(EOS_ID)

                    text_bytes += len(
                        text.encode("utf-8")
                    )

                    if split == "train":
                        train_buffer.extend(ids)
                        train_documents += 1
                        train_tokens += len(ids)

                    else:
                        validation_buffer.extend(ids)
                        validation_documents += 1
                        validation_tokens += len(ids)

                if train_buffer:
                    train_file.write(
                        np.asarray(
                            train_buffer,
                            dtype=TOKEN_DTYPE,
                        ).tobytes()
                    )

                if validation_buffer:
                    validation_file.write(
                        np.asarray(
                            validation_buffer,
                            dtype=TOKEN_DTYPE,
                        ).tobytes()
                    )

            train_file.flush()
            validation_file.flush()

            os.fsync(train_file.fileno())
            os.fsync(validation_file.fileno())

        if (
            temporary_train.stat().st_size
            != train_tokens * TOKEN_DTYPE.itemsize
        ):
            raise RuntimeError(
                "Training token file size mismatch"
            )

        if (
            temporary_validation.stat().st_size
            != validation_tokens * TOKEN_DTYPE.itemsize
        ):
            raise RuntimeError(
                "Validation token file size mismatch"
            )

        os.replace(temporary_train, train_path)
        os.replace(
            temporary_validation,
            validation_path,
        )

        elapsed = time.perf_counter() - started

        total_tokens = train_tokens + validation_tokens

        metadata = {
            "status": "completed",
            "format_version": FORMAT_VERSION,
            "hostname": socket.gethostname(),
            "source_shard": shard["filename"],
            "source_bytes": shard["size_bytes"],
            "tokenizer_sha256": current_hash,
            "vocabulary_size": VOCAB_SIZE,
            "dtype": "uint16-le",
            "eos_id": EOS_ID,
            "threads": threads,
            "batch_size": batch_size,
            "train_documents": train_documents,
            "validation_documents": validation_documents,
            "skipped_documents": skipped_documents,
            "train_tokens": train_tokens,
            "validation_tokens": validation_tokens,
            "total_tokens": total_tokens,
            "text_bytes": text_bytes,
            "output_bytes": total_tokens * 2,
            "elapsed_seconds": elapsed,
            "tokens_per_second": (
                total_tokens / elapsed
            ),
            "source_mib_per_second": (
                shard["size_bytes"] / 2**20 / elapsed
            ),
            "cached": False,
        }

        atomic_json_write(metadata_path, metadata)

        return metadata

    finally:
        temporary_train.unlink(missing_ok=True)
        temporary_validation.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(
        description="OptiWeave dataset preprocessing"
    )

    parser.add_argument(
        "--data-root",
        default=str(DATA_ROOT),
    )

    parser.add_argument(
        "--shard-index",
        type=int,
        default=0,
    )

    parser.add_argument(
        "--batch-size",
        type=int,
        default=256,
    )

    parser.add_argument(
        "--threads",
        type=int,
        default=4,
    )

    parser.add_argument(
        "--overwrite",
        action="store_true",
    )

    args = parser.parse_args()

    shards = load_manifest(args.data_root)

    if not 0 <= args.shard_index < len(shards):
        parser.error("Invalid shard index")

    shard = shards[args.shard_index]

    print(
        f"Processing: {shard['filename']}",
        flush=True,
    )

    result = process_shard(
        shard=shard,
        data_root=args.data_root,
        batch_size=args.batch_size,
        threads=args.threads,
        overwrite=args.overwrite,
    )

    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
