
import json
import os

from pathlib import Path

from datasets import load_dataset


ROOT = Path(
    os.getenv(
        "OPTIWEAVE_INSTRUCTION_ROOT",
        "/mnt/optiweave-data/instruction",
    )
).expanduser()

RAW_DIR = ROOT / "raw"
CACHE_DIR = ROOT / "cache"


DATASETS = {
    "alpaca": {
        "path": "tatsu-lab/alpaca",
        "name": None,
    },
    "dolly": {
        "path": "databricks/databricks-dolly-15k",
        "name": None,
    },
    "squad": {
        "path": "rajpurkar/squad",
        "name": None,
    },
    "sciq": {
        "path": "allenai/sciq",
        "name": None,
    },
    "openbookqa": {
        "path": "allenai/openbookqa",
        "name": "main",
    },
}


def main():

    RAW_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    CACHE_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    manifest = {}

    for key, config in DATASETS.items():

        print("\n" + "=" * 65)
        print("Dataset:", key)
        print("=" * 65)

        destination = RAW_DIR / key

        try:

            if destination.exists():

                from datasets import load_from_disk

                dataset = load_from_disk(
                    str(destination)
                )

                print("Using existing dataset")

            else:

                kwargs = {
                    "path": config["path"],
                    "cache_dir": str(CACHE_DIR),
                }

                if config["name"] is not None:
                    kwargs["name"] = config["name"]

                dataset = load_dataset(**kwargs)

                dataset.save_to_disk(
                    str(destination)
                )

            splits = {
                split: len(data)
                for split, data in dataset.items()
            }

            columns = {
                split: data.column_names
                for split, data in dataset.items()
            }

            print("Splits:", splits)
            print("Columns:", columns)

            if "train" in dataset:

                print("\nFirst training example:")

                print(
                    json.dumps(
                        dataset["train"][0],
                        indent=2,
                        ensure_ascii=False,
                        default=str,
                    )
                )

            manifest[key] = {
                "status": "completed",
                "source": config["path"],
                "configuration": config["name"],
                "splits": splits,
                "columns": columns,
                "fingerprints": {
                    split: data._fingerprint
                    for split, data in dataset.items()
                },
            }

        except Exception as error:

            print(
                f"FAILED: {key}: {error}"
            )

            manifest[key] = {
                "status": "failed",
                "source": config["path"],
                "error": str(error),
            }

    manifest_path = ROOT / "raw_manifest.json"

    manifest_path.write_text(
        json.dumps(
            manifest,
            indent=2,
            ensure_ascii=False,
        )
    )

    print("\n" + "=" * 65)
    print("DOWNLOAD SUMMARY")
    print("=" * 65)

    total = 0

    for key, info in manifest.items():

        count = info.get(
            "splits", {}
        ).get("train", 0)

        total += count

        print(
            f"{key:15s}"
            f"{info['status']:15s}"
            f"{count:>10,}"
        )

    print("-" * 40)
    print(f"Total training examples: {total:,}")

    print("Manifest:", manifest_path)


if __name__ == "__main__":
    main()
