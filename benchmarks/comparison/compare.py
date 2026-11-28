
import argparse
import json
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd


KEYS = ["operation", "size", "dtype", "threads"]

EXPECTED = set(product(
    ["matmul", "addition", "relu",
     "softmax", "linear", "mse"],
    [256, 512, 1024, 2048],
    ["float32", "float64"],
    [1, 2, 4, 8],
))


def load_results(path):

    report = json.loads(path.read_text())
    frame = pd.DataFrame(report["results"])

    if frame.duplicated(KEYS).any():
        raise ValueError(f"Duplicate configurations: {path}")

    keys = set(
        frame[KEYS].itertuples(index=False, name=None)
    )

    if keys != EXPECTED:
        raise ValueError(f"Incomplete configurations: {path}")

    for samples in frame["samples_ms"]:
        values = np.asarray(samples, dtype=float)

        if (
            len(values) != 20
            or not np.isfinite(values).all()
            or not (values > 0).all()
        ):
            raise ValueError(f"Invalid measurements: {path}")

    if not np.isfinite(frame["checksum"]).all():
        raise ValueError(f"Invalid checksum: {path}")

    print(f"PASS: {path.name}: {len(frame)} configurations")

    return frame


def compare(python, julia):

    frame = python.merge(
        julia,
        on=KEYS,
        suffixes=("_python", "_julia"),
        validate="one_to_one",
    )

    for language in ("python", "julia"):

        median = frame[f"median_ms_{language}"]

        if not np.isfinite(median).all() or not (median > 0).all():
            raise ValueError("Invalid median latency")

        frame[f"cv_{language}_percent"] = (
            frame[f"std_ms_{language}"]
            / frame[f"mean_ms_{language}"]
            * 100
        )

        frame[f"elements_per_second_{language}"] = (
            frame["size"] ** 2 / (median / 1000)
        )

    frame["julia_speedup"] = (
        frame["median_ms_python"]
        / frame["median_ms_julia"]
    )

    frame["winner"] = np.select(
        [
            frame["julia_speedup"] > 1.05,
            frame["julia_speedup"] < 1 / 1.05,
        ],
        ["julia", "python"],
        default="similar",
    )

    return frame


def summarize(frame):

    speedups = frame["julia_speedup"]

    return {
        "configurations": len(frame),
        "geometric_mean_julia_speedup": float(
            np.exp(np.log(speedups).mean())
        ),
        "median_julia_speedup": float(speedups.median()),
        "min_julia_speedup": float(speedups.min()),
        "max_julia_speedup": float(speedups.max()),
        "python_wins": int(
            frame["winner"].eq("python").sum()
        ),
        "julia_wins": int(
            frame["winner"].eq("julia").sum()
        ),
        "similar": int(
            frame["winner"].eq("similar").sum()
        ),
    }


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--root",
        default="results/cross_language",
    )

    args = parser.parse_args()
    root = Path(args.root)

    python = load_results(root / "python_full.json")
    julia = load_results(root / "julia_full.json")

    frame = compare(python, julia)

    summary = summarize(frame)

    summary["operations"] = [
        {"operation": name, **summarize(group)}
        for name, group in frame.groupby("operation")
    ]

    summary["precision"] = [
        {"dtype": name, **summarize(group)}
        for name, group in frame.groupby("dtype")
    ]

    summary["threads"] = [
        {"threads": int(name), **summarize(group)}
        for name, group in frame.groupby("threads")
    ]

    frame.drop(
        columns=["samples_ms_python", "samples_ms_julia"]
    ).to_csv(
        root / "comparison.csv",
        index=False,
    )

    output = json.dumps(
        summary,
        indent=2,
        allow_nan=False,
    )

    (root / "summary.json").write_text(output + "\n")

    print(output)
    print("\nPASS: Comparison reports generated")


if __name__ == "__main__":
    main()
