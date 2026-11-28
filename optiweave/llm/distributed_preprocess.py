
import argparse
import fcntl
import hashlib
import json
import time
from datetime import datetime, timezone
from pathlib import Path

import ray
from ray.util.scheduling_strategies import (
    NodeAffinitySchedulingStrategy,
)
from tqdm import tqdm

from optiweave.llm.preprocess import (
    DATA_ROOT,
    FORMAT_VERSION,
    load_manifest,
    process_shard,
    atomic_json_write,
)


@ray.remote(max_calls=1)
def preprocess_worker(shard, data_root, threads, batch_size):
    from optiweave.llm.preprocess import process_shard

    return process_shard(
        shard=shard,
        data_root=data_root,
        threads=threads,
        batch_size=batch_size,
    )


def load_calibration(path):
    data = json.loads(Path(path).read_text())

    return {
        result["hostname"]: result
        for result in data["results"]
    }


def discover_workers(calibration):
    workers = []

    for node in ray.nodes():
        if not node["Alive"]:
            continue

        hostname = node["NodeManagerHostname"]

        if hostname not in calibration:
            continue

        profile = calibration[hostname]

        threads = min(
            int(node["Resources"].get("CPU", 0)),
            profile["threads"],
        )

        if threads < 1:
            continue

        workers.append({
            "hostname": hostname,
            "node_id": node["NodeID"],
            "threads": threads,
            "rate": profile["tokens_per_second"],
            "initial_rate": profile["tokens_per_second"],
            "completed_shards": 0,
            "completed_tokens": 0,
            "processing_seconds": 0.0,
        })

    workers.sort(
        key=lambda worker: worker["rate"],
        reverse=True,
    )

    if not workers:
        raise RuntimeError("No calibrated workers available")

    return workers


def completed_metadata(shard, root, expected_hash):
    directory = (
        root / "tokenized" / Path(shard["filename"]).stem
    )

    metadata_path = directory / "metadata.json"

    if not metadata_path.exists():
        return None

    try:
        metadata = json.loads(metadata_path.read_text())

        valid = (
            metadata["status"] == "completed"
            and metadata["format_version"] == FORMAT_VERSION
            and metadata["tokenizer_sha256"] == expected_hash
            and metadata["source_shard"] == shard["filename"]
            and metadata["source_bytes"] == shard["size_bytes"]
            and (directory / "train.bin").stat().st_size
            == metadata["train_tokens"] * 2
            and (directory / "validation.bin").stat().st_size
            == metadata["validation_tokens"] * 2
        )

        return metadata if valid else None

    except (OSError, ValueError, KeyError):
        return None


def run_preprocessing(
    calibration_path,
    mode="adaptive",
    max_shards=None,
    batch_size=256,
    data_root=DATA_ROOT,
):
    root = Path(data_root)

    expected_hash = hashlib.sha256(
        (root / "tokenizer/tokenizer.json").read_bytes()
    ).hexdigest()

    all_shards = load_manifest(root)

    pending = []
    existing = []

    for shard in all_shards:
        metadata = completed_metadata(
            shard, root, expected_hash
        )

        if metadata is None:
            pending.append(shard)
        else:
            existing.append(metadata)

    print(f"Dataset shards: {len(all_shards)}")
    print(f"Previously completed: {len(existing)}")
    print(f"Remaining: {len(pending)}")

    if max_shards is not None:
        pending = pending[:max_shards]

    if not pending:
        print("No remaining shards to process.")
        return

    calibration = load_calibration(calibration_path)

    ray.init(
        address="auto",
        runtime_env={
            "py_modules": ["./optiweave"],
        },
    )

    try:
        workers = discover_workers(calibration)

        if mode == "single":
            workers = workers[:1]

        print(f"\nExecution mode: {mode}")
        print(f"Selected shards: {len(pending)}")
        print(f"Active workers: {len(workers)}")

        for worker in workers:
            print(
                f"  {worker['hostname']}: "
                f"{worker['threads']} threads, "
                f"{worker['rate']:,.0f} tokens/s"
            )

        output_dir = Path("results/llm/preprocessing")
        output_dir.mkdir(parents=True, exist_ok=True)

        timestamp = datetime.now(timezone.utc).strftime(
            "%Y%m%d_%H%M%S_%f"
        )

        output_path = (
            output_dir / f"{timestamp}_{mode}.json"
        )

        # Equal mode uses fixed per-worker queues.
        queues = {
            worker["hostname"]: []
            for worker in workers
        }

        if mode == "equal":
            for index, shard in enumerate(pending):
                worker = workers[index % len(workers)]
                queues[worker["hostname"]].append(shard)

        # Adaptive and single modes use a shared queue.
        shared_queue = (
            sorted(
                pending,
                key=lambda shard: shard["size_bytes"],
                reverse=True,
            )
            if mode != "equal"
            else []
        )

        futures = {}
        results = []
        failures = []

        total_bytes = sum(
            shard["size_bytes"] for shard in pending
        )

        started = time.perf_counter()
        processed_bytes = 0
        processed_tokens = 0

        def submit_next(worker):
            queue = (
                queues[worker["hostname"]]
                if mode == "equal"
                else shared_queue
            )

            if not queue:
                return

            shard = queue.pop(0)

            future = preprocess_worker.options(
                num_cpus=worker["threads"],
                max_retries=0,
                scheduling_strategy=(
                    NodeAffinitySchedulingStrategy(
                        node_id=worker["node_id"],
                        soft=False,
                    )
                ),
            ).remote(
                shard,
                str(root),
                worker["threads"],
                batch_size,
            )

            futures[future] = (worker, shard)

        def save_summary(status):
            elapsed = time.perf_counter() - started

            summary = {
                "status": status,
                "mode": mode,
                "calibration": str(calibration_path),
                "selected_shards": len(pending),
                "previously_completed": len(existing),
                "completed_shards": len(results),
                "failed_shards": len(failures),
                "processed_bytes": processed_bytes,
                "processed_tokens": processed_tokens,
                "elapsed_seconds": elapsed,
                "tokens_per_second": (
                    processed_tokens / max(elapsed, 1e-9)
                ),
                "workers": workers,
                "results": results,
                "failures": failures,
            }

            atomic_json_write(output_path, summary)

        progress = tqdm(
            total=total_bytes,
            desc=f"Preprocessing ({mode})",
            unit="B",
            unit_scale=True,
            unit_divisor=1000,
            dynamic_ncols=True,
            smoothing=0.1,
        )

        try:
            for worker in workers:
                submit_next(worker)

            while futures:
                completed, _ = ray.wait(
                    list(futures),
                    num_returns=1,
                )

                future = completed[0]
                worker, shard = futures.pop(future)

                try:
                    result = ray.get(future)

                except Exception as error:
                    failures.append({
                        "hostname": worker["hostname"],
                        "shard": shard["filename"],
                        "error": str(error),
                    })

                    tqdm.write(
                        f"FAILED {worker['hostname']}: "
                        f"{shard['filename']}"
                    )

                    save_summary("running_with_errors")

                    # Stop assigning work to this worker.
                    continue

                results.append(result)

                worker["completed_shards"] += 1
                worker["completed_tokens"] += (
                    result["total_tokens"]
                )
                worker["processing_seconds"] += (
                    result["elapsed_seconds"]
                )

                processed_bytes += result["source_bytes"]
                processed_tokens += result["total_tokens"]

                if mode == "adaptive":
                    # Exponential moving average.
                    worker["rate"] = (
                        0.7 * worker["rate"]
                        + 0.3 * result["tokens_per_second"]
                    )

                progress.update(result["source_bytes"])

                elapsed = time.perf_counter() - started

                progress.set_postfix_str(
                    f"{len(results)}/{len(pending)} shards, "
                    f"{processed_tokens / 1e9:.2f}B tokens, "
                    f"{processed_tokens / elapsed / 1e6:.2f}M/s"
                )

                tqdm.write(
                    f"Completed {worker['hostname']}: "
                    f"{Path(shard['filename']).name} | "
                    f"{result['total_tokens']:,} tokens | "
                    f"{result['elapsed_seconds']:.2f}s | "
                    f"{result['tokens_per_second']:,.0f} tok/s"
                )

                save_summary("running")
                submit_next(worker)

        except KeyboardInterrupt:
            for future in futures:
                ray.cancel(future, force=True)

            save_summary("interrupted")
            raise

        finally:
            progress.close()

        elapsed = time.perf_counter() - started

        successful = (
            not failures
            and len(results) == len(pending)
        )

        save_summary(
            "completed" if successful else "incomplete"
        )

        print("\nPreprocessing summary")
        print("-" * 80)

        print(
            f"{'Node':<20}"
            f"{'Shards':>8}"
            f"{'Tokens':>18}"
            f"{'Tokens/s':>16}"
        )

        for worker in workers:
            seconds = worker["processing_seconds"]

            rate = (
                worker["completed_tokens"] / seconds
                if seconds > 0
                else 0
            )

            print(
                f"{worker['hostname']:<20}"
                f"{worker['completed_shards']:>8}"
                f"{worker['completed_tokens']:>18,}"
                f"{rate:>16,.0f}"
            )

        print(f"\nCompleted shards: {len(results)}")
        print(f"Failed shards: {len(failures)}")
        print(f"Total tokens: {processed_tokens:,}")
        print(f"Wall time: {elapsed:.2f}s")
        print(
            f"Aggregate throughput: "
            f"{processed_tokens / elapsed:,.0f} tokens/s"
        )
        print(f"Results saved: {output_path}")

        if not successful:
            raise RuntimeError(
                "Preprocessing incomplete. "
                "Inspect results and rerun to resume."
            )

    finally:
        ray.shutdown()


def main():
    parser = argparse.ArgumentParser(
        description="OptiWeave distributed preprocessing"
    )

    parser.add_argument("--calibration", required=True)

    parser.add_argument(
        "--mode",
        choices=["single", "equal", "adaptive"],
        default="adaptive",
    )

    parser.add_argument("--max-shards", type=int)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--data-root", default=str(DATA_ROOT))

    args = parser.parse_args()

    if args.batch_size < 1:
        parser.error("Batch size must be positive")

    if args.max_shards is not None and args.max_shards < 1:
        parser.error("Maximum shards must be positive")

    # Prevent simultaneous driver runs on the head node.
    lock_path = Path.home() / ".optiweave-preprocessing.lock"

    with lock_path.open("a") as lock:
        try:
            fcntl.flock(
                lock.fileno(),
                fcntl.LOCK_EX | fcntl.LOCK_NB,
            )
        except BlockingIOError:
            raise RuntimeError(
                "Another preprocessing driver is running"
            )

        run_preprocessing(
            calibration_path=args.calibration,
            mode=args.mode,
            max_shards=args.max_shards,
            batch_size=args.batch_size,
            data_root=args.data_root,
        )


if __name__ == "__main__":
    main()
