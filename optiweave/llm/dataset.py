
import hashlib
from pathlib import Path

import pyarrow.parquet as pq


def document_split(document_id, text):

    identity = document_id or text

    digest = hashlib.blake2b(
        identity.encode("utf-8"),
        digest_size=8
    ).digest()

    value = int.from_bytes(
        digest,
        byteorder="big"
    )

    if value % 100 == 0:
        return "validation"

    return "train"


def discover_parquet_files(raw_dir):

    raw_dir = Path(raw_dir).expanduser()

    files = sorted(
        raw_dir.rglob("*.parquet")
    )

    if not files:
        raise FileNotFoundError(
            f"No Parquet files found in {raw_dir}"
        )

    return files


def iter_documents(
    files,
    split=None,
    batch_size=1000
):

    for path in files:

        parquet = pq.ParquetFile(path)

        for batch in parquet.iter_batches(
            batch_size=batch_size,
            columns=["id", "text"]
        ):

            for document in batch.to_pylist():

                text = document["text"]

                if not text or not text.strip():
                    continue

                document_id = document["id"]

                assigned_split = document_split(
                    document_id,
                    text
                )

                if (
                    split is not None
                    and assigned_split != split
                ):
                    continue

                yield {
                    "id": document_id,
                    "text": text,
                    "split": assigned_split
                }
