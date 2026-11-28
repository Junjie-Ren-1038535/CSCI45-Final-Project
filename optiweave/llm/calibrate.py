
import argparse
import csv
import hashlib
import json
import os
import socket
import time
from datetime import datetime, timezone
from pathlib import Path

import ray
from ray.util.scheduling_strategies import (
    NodeAffinitySchedulingStrategy,
)


DATA_ROOT = "/mnt/optiweave-data"

THREAD_LIMITS = {
    "gpu-1": 16,
    "gpu-worker": 4,
    "homelab-head": 8,
}

EXPECTED_HASH = (
    "3c834c8cf967015360175f065b1955526"
    "b7ad75d8c76b199292311c34ee628f6"
)


@ray.remote(max_calls=1)
def calibrate_worker(
    data_root,
    shard_filename,
    threads,
    max_documents,
    batch_size,
):
    os.environ["TOKENIZERS_PARALLELISM"] = "true"
    os.environ["RAYON_NUM_THREADS"] = str(threads)

    import pyarrow.parquet as pq
    from tokenizers import Tokenizer

    root = Path(data_root)

    tokenizer_path = (
        root / "tokenizer" / "tokenizer.json"
    )

    actual_hash = hashlib.sha256(
        tokenizer_path.read_bytes()
    ).hexdigest()

    if actual_hash != EXPECTED_HASH:
        raise RuntimeError("Tokenizer hash mismatch")

    tokenizer = Tokenizer.from_file(
        str(tokenizer_path)
    )

    tokenizer.encode_special_tokens = True

    # Initialize tokenizer thread pool before timing.
    tokenizer.encode_batch(
        ["OptiWeave calibration warmup"] * 256,
        add_special_tokens=False,
    )

    source = root / "raw" / shard_filename

    documents = 0
    tokens = 0
    text_bytes = 0

    read_seconds = 0.0
    encoding_seconds = 0.0

    started = time.perf_counter()

    parquet = pq.ParquetFile(source)

    batches = iter(
        parquet.iter_batches(
            batch_size=batch_size,
            columns=["text"],
        )
    )

    while documents < max_documents:
        read_started = time.perf_counter()

        try:
            batch = next(batches)
        except StopIteration:
            break

        texts = [
            text
            for text in batch.column(0).to_pylist()
            if text and text.strip()
        ]

        remaining = max_documents - documents
        texts = texts[:remaining]

        read_seconds += (
            time.perf_counter() - read_started
        )

        if not texts:
            continue

        encode_started = time.perf_counter()

        encodings = tokenizer.encode_batch(
            texts,
            add_special_tokens=False,
        )

        encoding_seconds += (
            time.perf_counter() - encode_started
        )

        documents += len(texts)

        tokens += sum(
            len(encoding.ids) + 1
            for encoding in encodings
        )

        text_bytes += sum(
            len(text.encode("utf-8"))
            for text in texts
        )

    elapsed = time.perf_counter() - started

    if documents != max_documents:
        raise RuntimeError(
            "Insufficient calibration documents"
        )

    return {
        "hostname": socket.gethostname(),
        "node_id": (
            ray.get_runtime_context().get_node_id()
        ),
        "threads": threads,
        "documents": documents,
        "tokens": tokens,
        "text_bytes": text_bytes,
        "read_seconds": read_seconds,
        "encoding_seconds": encoding_seconds,
        "elapsed_seconds": elapsed,
        "documents_per_second": documents / elapsed,
        "tokens_per_second": tokens / elapsed,
        "text_mib_per_second": (
            text_bytes / 2**20 / elapsed
        ),
    }


def run_calibration(
    max_documents=20000,
    batch_size=256,
    concurrent=False,
):
    ray.init(address="auto")

    nodes = sorted(
        [
            node
            for node in ray.nodes()
            if node["Alive"]
            and node["Resources"].get("CPU", 0) > 0
        ],
        key=lambda node: node["NodeManagerHostname"],
    )

    shard_filename = (
        "sample/100BT/000_00000.parquet"
    )

    results = []
    futures = []

    started = time.perf_counter()

    for node in nodes:
        hostname = node["NodeManagerHostname"]

        available_cpus = int(
            node["Resources"]["CPU"]
        )

        threads = min(
            available_cpus,
            THREAD_LIMITS.get(
                hostname,
                available_cpus,
            ),
        )

        print(
            f"Calibrating {hostname}: "
            f"{threads} threads",
            flush=True,
        )

        future = calibrate_worker.options(
            num_cpus=threads,
            scheduling_strategy=(
                NodeAffinitySchedulingStrategy(
                    node_id=node["NodeID"],
                    soft=False,
                )
            ),
        ).remote(
            DATA_ROOT,
            shard_filename,
            threads,
            max_documents,
            batch_size,
        )

        if concurrent:
            futures.append(future)
        else:
            result = ray.get(future)
            results.append(result)

            print(
                f"  {result['tokens_per_second']:,.0f}"
                " tokens/s",
                flush=True,
            )

    while futures:
        completed, futures = ray.wait(
            futures,
            num_returns=1,
        )

        result = ray.get(completed[0])
        results.append(result)

        print(
            f"Completed {result['hostname']}: "
            f"{result['tokens_per_second']:,.0f}"
            " tokens/s",
            flush=True,
        )

    wall_seconds = time.perf_counter() - started

    if len({
        (r["documents"], r["tokens"], r["text_bytes"])
        for r in results
    }) != 1:
        raise RuntimeError(
            "Calibration inputs or outputs differ"
        )

    results.sort(
        key=lambda result: result["tokens_per_second"],
        reverse=True,
    )

    total_rate = sum(
        result["tokens_per_second"]
        for result in results
    )

    print("\nWorker calibration results")
    print("-" * 76)

    print(
        f"{'Node':<20}"
        f"{'Threads':>9}"
        f"{'Tokens/s':>16}"
        f"{'Seconds':>12}"
        f"{'Weight':>12}"
    )

    for result in results:
        result["weight"] = (
            result["tokens_per_second"] / total_rate
        )

        print(
            f"{result['hostname']:<20}"
            f"{result['threads']:>9}"
            f"{result['tokens_per_second']:>16,.0f}"
            f"{result['elapsed_seconds']:>12.3f}"
            f"{result['weight']:>11.2%}"
        )

    total_tokens = sum(
        result["tokens"]
        for result in results
    )

    print(f"\nWorkers: {len(results)}")
    print(f"Sum of worker rates: {total_rate:,.0f} tokens/s")
    print(f"Wall time: {wall_seconds:.3f} seconds")
    print(
        f"Observed wall-clock throughput: "
        f"{total_tokens / wall_seconds:,.0f} tokens/s"
    )

    output_dir = Path("results/llm/calibration")
    output_dir.mkdir(parents=True, exist_ok=True)

    mode = "concurrent" if concurrent else "sequential"

    timestamp = datetime.now(timezone.utc).strftime(
        "%Y%m%d_%H%M%S_%f"
    )

    output_path = (
        output_dir / f"{timestamp}_{mode}"
    )

    with output_path.with_suffix(".csv").open(
        "w", newline=""
    ) as file:
        writer = csv.DictWriter(
            file,
            fieldnames=list(results[0].keys()),
        )

        writer.writeheader()
        writer.writerows(results)

    summary = {
        "mode": mode,
        "workers": len(results),
        "documents_per_worker": max_documents,
        "batch_size": batch_size,
        "wall_seconds": wall_seconds,
        "total_tokens": total_tokens,
        "sum_worker_rates": total_rate,
        "wall_tokens_per_second": (
            total_tokens / wall_seconds
        ),
        "results": results,
    }

    output_path.with_suffix(".json").write_text(
        json.dumps(summary, indent=2)
    )

    print(f"\nResults saved: {output_path}")

    ray.shutdown()


def main():
    parser = argparse.ArgumentParser(
        description="OptiWeave tokenization calibration"
    )

    parser.add_argument(
        "--documents",
        type=int,
        default=20000,
    )

    parser.add_argument(
        "--batch-size",
        type=int,
        default=256,
    )

    parser.add_argument(
        "--concurrent",
        action="store_true",
    )

    args = parser.parse_args()

    if args.documents < 1 or args.batch_size < 1:
        parser.error("Arguments must be positive")

    run_calibration(
        max_documents=args.documents,
        batch_size=args.batch_size,
        concurrent=args.concurrent,
    )


if __name__ == "__main__":
    main()
