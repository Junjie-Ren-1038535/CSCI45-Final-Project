
import hashlib
import json
import time

from pathlib import Path

from tokenizers import Tokenizer

from .dataset import (
    discover_parquet_files,
    iter_documents
)


def validate_tokenizer():

    root = Path.home() / "optiweave-data"

    tokenizer_path = root / "tokenizer/tokenizer.json"
    metadata_path = root / "tokenizer/metadata.json"

    metadata = json.loads(
        metadata_path.read_text()
    )

    tokenizer = Tokenizer.from_file(
        str(tokenizer_path)
    )

    actual_hash = hashlib.sha256(
        tokenizer_path.read_bytes()
    ).hexdigest()

    assert actual_hash == metadata["tokenizer_sha256"]
    assert tokenizer.get_vocab_size() == 16384

    for token, expected_id in metadata["special_tokens"].items():
        assert tokenizer.token_to_id(token) == expected_id

    print("\nOptiWeave Tokenizer Validation")
    print("=" * 70)

    print("Vocabulary:", tokenizer.get_vocab_size())
    print("SHA256 verification: PASS")
    print("Special token verification: PASS")

    samples = {
        "English": (
            "Artificial intelligence is transforming science."
        ),
        "Technical": (
            "Distributed computing improves GPU utilization."
        ),
        "Mathematics": (
            "The derivative of x^2 is 2x."
        ),
        "Python": (
            "def square(x):\n    return x ** 2"
        ),
        "Numbers": (
            "1234567890 3.14159265359"
        ),
        "Unicode": (
            "Caf\u00e9 \u2014 na\u00efve \u2014 r\u00e9sum\u00e9"
        ),
        "Persian": (
            "هوش مصنوعی آینده جهان را تغییر می‌دهد."
        ),
        "Whitespace": (
            "Hello\n\nWorld\t  OptiWeave"
        ),
        "Emoji": (
            "Machine learning \U0001f680"
        )
    }

    passed = 0

    for name, text in samples.items():

        encoded = tokenizer.encode(text)

        decoded = tokenizer.decode(
            encoded.ids,
            skip_special_tokens=False
        )

        success = decoded == text

        byte_count = len(text.encode("utf-8"))
        token_count = len(encoded.ids)

        print("\nTest:", name)
        print("Original:", repr(text))
        print("Tokens:", encoded.tokens)
        print("Token IDs:", encoded.ids)
        print("Token count:", token_count)
        print(
            "Bytes/token:",
            round(byte_count / token_count, 3)
        )
        print("Decoded:", repr(decoded))
        print("Round-trip:", "PASS" if success else "FAIL")

        assert success, f"Round-trip failed: {name}"
        assert 1 not in encoded.ids

        passed += 1

    print("\nRound-trip tests:", f"{passed}/{len(samples)}")

    print("\nHeld-out Corpus Evaluation")
    print("=" * 70)

    files = discover_parquet_files(
        root / "raw"
    )[:2]

    documents = []

    for document in iter_documents(
        files,
        split="validation"
    ):

        documents.append(document["text"])

        if len(documents) >= 5000:
            break

    if not documents:
        raise RuntimeError("No validation documents found")

    total_bytes = sum(
        len(text.encode("utf-8"))
        for text in documents
    )

    start = time.perf_counter()

    encoded_documents = tokenizer.encode_batch(
        documents
    )

    elapsed = time.perf_counter() - start

    total_tokens = sum(
        len(encoded.ids)
        for encoded in encoded_documents
    )

    unknown_tokens = sum(
        encoded.ids.count(1)
        for encoded in encoded_documents
    )

    roundtrip_failures = sum(
        tokenizer.decode(
            encoded.ids,
            skip_special_tokens=False
        ) != text
        for text, encoded in zip(
            documents,
            encoded_documents
        )
    )

    assert total_tokens > 0

    results = {
        "vocabulary_size": tokenizer.get_vocab_size(),
        "roundtrip_tests_passed": passed,
        "validation_documents": len(documents),
        "validation_text_bytes": total_bytes,
        "validation_tokens": total_tokens,
        "bytes_per_token": total_bytes / total_tokens,
        "tokens_per_document": total_tokens / len(documents),
        "unknown_tokens": unknown_tokens,
        "roundtrip_failures": roundtrip_failures,
        "encoding_seconds": elapsed,
        "tokens_per_second": total_tokens / elapsed,
        "mib_per_second": total_bytes / 1024**2 / elapsed,
        "tokenizer_sha256": actual_hash
    }

    for key, value in results.items():

        if isinstance(value, float):
            print(f"{key}: {value:,.4f}")
        else:
            print(f"{key}: {value}")

    output_path = (
        root / "tokenizer/validation.json"
    )

    output_path.write_text(
        json.dumps(results, indent=2)
    )

    assert unknown_tokens == 0
    assert roundtrip_failures == 0

    print("\nAll tokenizer validation tests passed.")
    print("Results saved:", output_path)


if __name__ == "__main__":
    validate_tokenizer()
