
import argparse
import hashlib
import json
import time

from pathlib import Path

from tokenizers import Tokenizer
from tokenizers import models
from tokenizers import trainers
from tokenizers import pre_tokenizers
from tokenizers import decoders

from .dataset import (
    discover_parquet_files,
    iter_documents
)


SPECIAL_TOKENS = [
    "<pad>",
    "<unk>",
    "<bos>",
    "<eos>"
]


def train_tokenizer(
    raw_dir,
    output_dir,
    vocab_size=16384,
    max_documents=100000,
    max_mib=256,
    max_shards=2
):

    output_dir = Path(output_dir).expanduser()
    output_dir.mkdir(parents=True, exist_ok=True)

    files = discover_parquet_files(
        raw_dir
    )[:max_shards]

    tokenizer = Tokenizer(
        models.BPE(unk_token="<unk>")
    )

    tokenizer.pre_tokenizer = (
        pre_tokenizers.ByteLevel(
            add_prefix_space=False
        )
    )

    tokenizer.decoder = decoders.ByteLevel()

    trainer = trainers.BpeTrainer(
        vocab_size=vocab_size,
        min_frequency=2,
        special_tokens=SPECIAL_TOKENS,
        initial_alphabet=(
            pre_tokenizers.ByteLevel.alphabet()
        ),
        max_token_length=32,
        show_progress=True
    )

    stats = {
        "documents": 0,
        "text_bytes": 0
    }

    max_bytes = max_mib * 1024**2

    def training_iterator():

        for document in iter_documents(
            files,
            split="train"
        ):

            text = document["text"]
            text_bytes = len(text.encode("utf-8"))

            if stats["documents"] >= max_documents:
                break

            if (
                stats["text_bytes"] + text_bytes
                > max_bytes
            ):
                break

            stats["documents"] += 1
            stats["text_bytes"] += text_bytes

            yield text

    print("\nOptiWeave Tokenizer Training")
    print("=" * 65)

    print("Algorithm: Byte-level BPE")
    print("Target vocabulary:", vocab_size)
    print("Maximum documents:", max_documents)
    print("Maximum text MiB:", max_mib)
    print("Source shards:", len(files))

    for path in files:
        print(" ", path.name)

    print("=" * 65)

    start = time.perf_counter()

    tokenizer.train_from_iterator(
        training_iterator(),
        trainer=trainer
    )

    elapsed = time.perf_counter() - start

    if stats["documents"] == 0:
        raise RuntimeError(
            "No training documents found"
        )

    tokenizer_path = output_dir / "tokenizer.json"

    tokenizer.save(str(tokenizer_path))

    tokenizer_hash = hashlib.sha256(
        tokenizer_path.read_bytes()
    ).hexdigest()

    metadata = {
        "algorithm": "byte-level BPE",
        "vocab_size": tokenizer.get_vocab_size(),
        "training_documents": stats["documents"],
        "training_text_bytes": stats["text_bytes"],
        "training_seconds": elapsed,
        "tokenizer_sha256": tokenizer_hash,
        "source_shards": [
            path.name for path in files
        ],
        "special_tokens": {
            token: tokenizer.token_to_id(token)
            for token in SPECIAL_TOKENS
        }
    }

    metadata_path = output_dir / "metadata.json"

    metadata_path.write_text(
        json.dumps(metadata, indent=2)
    )

    print("\nTokenizer Training Complete")
    print("=" * 65)

    print("Vocabulary:", tokenizer.get_vocab_size())

    print(
        "Training documents:",
        stats["documents"]
    )

    print(
        "Training text:",
        f"{stats['text_bytes'] / 1024**2:.2f} MiB"
    )

    print(
        "Training time:",
        f"{elapsed:.2f} seconds"
    )

    print("Tokenizer:", tokenizer_path)
    print("SHA256:", tokenizer_hash)

    print("\nSpecial tokens:")

    for token in SPECIAL_TOKENS:
        print(token, tokenizer.token_to_id(token))

    print("=" * 65)

    return tokenizer


def main():

    parser = argparse.ArgumentParser(
        description="Train OptiWeave tokenizer"
    )

    parser.add_argument(
        "--raw-dir",
        default="~/optiweave-data/raw"
    )

    parser.add_argument(
        "--output",
        default="~/optiweave-data/tokenizer"
    )

    parser.add_argument(
        "--vocab-size",
        type=int,
        default=16384
    )

    parser.add_argument(
        "--max-documents",
        type=int,
        default=100000
    )

    parser.add_argument(
        "--max-mib",
        type=int,
        default=256
    )

    parser.add_argument(
        "--max-shards",
        type=int,
        default=2
    )

    args = parser.parse_args()

    train_tokenizer(
        raw_dir=args.raw_dir,
        output_dir=args.output,
        vocab_size=args.vocab_size,
        max_documents=args.max_documents,
        max_mib=args.max_mib,
        max_shards=args.max_shards
    )


if __name__ == "__main__":
    main()
