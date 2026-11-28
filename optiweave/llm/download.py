
import argparse
import json
import time

from pathlib import Path
from datetime import datetime, timezone
from tqdm import tqdm

from huggingface_hub import HfApi, hf_hub_download


REPO_ID = "HuggingFaceFW/fineweb-edu"

REVISION = (
    "87f09149ef4734204d70ed1d046ddc9ca3f2b8f9"
)

DATASET_GROUP = "sample/100BT"


def discover_shards():

    api = HfApi()

    info = api.dataset_info(
        repo_id=REPO_ID,
        revision=REVISION,
        files_metadata=True
    )

    shards = []

    for file in info.siblings:

        if not file.rfilename.startswith(
            DATASET_GROUP + "/"
        ):
            continue

        if not file.rfilename.endswith(".parquet"):
            continue

        shards.append({
            "filename": file.rfilename,
            "size_bytes": file.size
        })

    return sorted(
        shards,
        key=lambda item: item["filename"]
    )


def download_dataset(output_dir, max_shards=None):

    output_dir = Path(output_dir).expanduser()

    raw_dir = output_dir / "raw"
    manifest_dir = output_dir / "manifests"

    raw_dir.mkdir(parents=True, exist_ok=True)
    manifest_dir.mkdir(parents=True, exist_ok=True)

    shards = discover_shards()

    if not shards:
        raise RuntimeError("No dataset shards found")

    if max_shards is not None:
        shards = shards[:max_shards]

    total_bytes = sum(
        shard["size_bytes"] for shard in shards
    )

    print("\nOptiWeave Dataset Acquisition")
    print("=" * 70)
    print("Repository:", REPO_ID)
    print("Revision:", REVISION)
    print("Dataset:", DATASET_GROUP)
    print("Selected shards:", len(shards))
    print(f"Selected size: {total_bytes / 1e9:.2f} GB")
    print("Destination:", raw_dir)
    print("=" * 70)

    manifest = {
        "repository": REPO_ID,
        "revision": REVISION,
        "dataset_group": DATASET_GROUP,
        "updated_at": datetime.now(
            timezone.utc
        ).isoformat(),
        "selected_bytes": total_bytes,
        "shards": []
    }

    manifest_path = (
        manifest_dir / "fineweb_edu_100bt.json"
    )

    completed_bytes = 0
    downloaded_bytes = 0
    start = time.perf_counter()

    progress_bar = tqdm(
        total=total_bytes,
        desc="FineWeb-Edu",
        unit="B",
        unit_scale=True,
        unit_divisor=1000,
        dynamic_ncols=True,
        smoothing=0.1
    )

    for index, shard in enumerate(shards, start=1):

        filename = shard["filename"]
        expected_size = shard["size_bytes"]

        local_path = raw_dir / filename

        print(f"\nShard {index}/{len(shards)}")
        print(filename)

        shard_start = time.perf_counter()

        cached = (
            local_path.exists()
            and local_path.stat().st_size == expected_size
        )

        if cached:

            print("Already downloaded")

        else:

            local_path = Path(
                hf_hub_download(
                    repo_id=REPO_ID,
                    repo_type="dataset",
                    filename=filename,
                    revision=REVISION,
                    local_dir=raw_dir
                )
            )

        actual_size = local_path.stat().st_size

        if actual_size != expected_size:
            raise RuntimeError(
                f"Size mismatch: {filename}"
            )

        elapsed = time.perf_counter() - shard_start

        completed_bytes += actual_size

        progress_bar.update(actual_size)
        progress_bar.set_postfix_str(
            f"Shards: {index}/{len(shards)}"
        )

        if not cached:
            downloaded_bytes += actual_size

        manifest["shards"].append({
            "filename": filename,
            "local_path": str(local_path),
            "size_bytes": actual_size,
            "elapsed_seconds": elapsed,
            "cached": cached,
            "status": "completed"
        })

        temporary_path = manifest_path.with_suffix(
            ".json.tmp"
        )

        temporary_path.write_text(
            json.dumps(manifest, indent=2)
        )

        temporary_path.replace(manifest_path)

        progress = completed_bytes / total_bytes * 100

        print(f"Size: {actual_size / 1e9:.2f} GB")
        print(f"Elapsed: {elapsed:.2f} seconds")

        if not cached and elapsed > 0:
            print(
                f"Effective rate: "
                f"{actual_size / elapsed / 1e6:.2f} MB/s"
            )

        print(f"Overall progress: {progress:.2f}%")

    progress_bar.close()
    elapsed = time.perf_counter() - start

    print("\nDataset Acquisition Complete")
    print("=" * 70)
    print("Completed shards:", len(shards))
    print(
        f"Available dataset: "
        f"{completed_bytes / 1e9:.2f} GB"
    )
    print(
        f"Newly acquired data: "
        f"{downloaded_bytes / 1e9:.2f} GB"
    )
    print(f"Total runtime: {elapsed:.2f} seconds")
    print("Manifest:", manifest_path)
    print("=" * 70)


def main():

    parser = argparse.ArgumentParser(
        description="OptiWeave dataset acquisition"
    )

    parser.add_argument(
        "--output",
        default="~/optiweave-data"
    )

    parser.add_argument(
        "--max-shards",
        type=int,
        default=None
    )

    args = parser.parse_args()

    if (
        args.max_shards is not None
        and args.max_shards <= 0
    ):
        parser.error("--max-shards must be positive")

    download_dataset(
        output_dir=args.output,
        max_shards=args.max_shards
    )


if __name__ == "__main__":
    main()
