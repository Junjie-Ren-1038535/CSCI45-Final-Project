
import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def geometric_mean(values):
    return np.exp(np.log(values).mean())


def save(fig, output, name):
    fig.tight_layout()

    for extension in ("png", "svg"):
        fig.savefig(
            output / f"{name}.{extension}",
            dpi=180,
            bbox_inches="tight",
        )

    plt.close(fig)
    print(f"Saved: {name}")


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--root",
        default="results/cross_language",
    )

    args = parser.parse_args()

    root = Path(args.root)
    output = root / "figures"
    output.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(root / "comparison.csv")

    assert len(df) == 192
    assert (df["julia_speedup"] > 0).all()

    plt.rcParams.update({
        "font.size": 10,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "figure.facecolor": "white",
    })

    # 1. Operation speedup.
    speedup = (
        df.groupby("operation")["julia_speedup"]
        .apply(geometric_mean)
        .sort_values()
    )

    fig, ax = plt.subplots(figsize=(8, 4.5))

    ax.barh(speedup.index, speedup.values)
    ax.axvline(1, linestyle="--", color="black")

    ax.set_xlabel("Julia speedup relative to Python")
    ax.set_title("Cross-language performance by operation")

    for index, value in enumerate(speedup):
        ax.text(value + 0.02, index, f"{value:.3f}x",
                va="center")

    ax.set_xlim(0, max(1.2, speedup.max() + 0.2))

    save(fig, output, "operation_speedup")

    # 2. Matrix-size scaling.
    subset = df[
        (df["operation"] == "matmul")
        & (df["dtype"] == "float32")
        & (df["threads"] == 4)
    ].sort_values("size")

    fig, ax = plt.subplots(figsize=(8, 4.5))

    for language in ("python", "julia"):
        ax.plot(
            subset["size"],
            subset[f"median_ms_{language}"],
            marker="o",
            label=language.capitalize(),
        )

    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    ax.set_xticks(subset["size"])
    ax.set_xticklabels(subset["size"])

    ax.set_xlabel("Matrix dimension")
    ax.set_ylabel("Median latency (ms)")
    ax.set_title("Float32 matrix multiplication — 4 BLAS threads")
    ax.legend()
    ax.grid(alpha=0.2)

    save(fig, output, "matrix_size_scaling")

    # 3. BLAS thread scaling.
    subset = df[
        (df["operation"] == "matmul")
        & (df["size"] == 2048)
        & (df["dtype"] == "float32")
    ].sort_values("threads")

    fig, ax = plt.subplots(figsize=(8, 4.5))

    for language in ("python", "julia"):
        latency = subset[f"median_ms_{language}"]
        baseline = latency.iloc[0]

        ax.plot(
            subset["threads"],
            baseline / latency,
            marker="o",
            label=language.capitalize(),
        )

    ax.plot(
        subset["threads"],
        subset["threads"],
        linestyle="--",
        label="Ideal scaling",
        color="gray",
    )

    ax.set_xticks([1, 2, 4, 8])
    ax.set_xlabel("BLAS threads")
    ax.set_ylabel("Speedup over one thread")
    ax.set_title("2048 x 2048 matrix multiplication")
    ax.legend()
    ax.grid(alpha=0.2)

    save(fig, output, "thread_scaling")

    # 4. Precision comparison.
    precision = (
        df.groupby(["operation", "dtype"])["julia_speedup"]
        .apply(geometric_mean)
        .unstack()
    )

    fig, ax = plt.subplots(figsize=(9, 4.5))

    precision.plot(kind="bar", ax=ax)
    ax.axhline(1, linestyle="--", color="black")

    ax.set_ylabel("Julia speedup relative to Python")
    ax.set_xlabel("Operation")
    ax.set_title("Float32 and Float64 performance comparison")
    ax.tick_params(axis="x", rotation=0)

    save(fig, output, "precision_comparison")

    # 5. Timing variability.
    fig, ax = plt.subplots(figsize=(8, 4.5))

    ax.boxplot(
        [
            df["cv_python_percent"],
            df["cv_julia_percent"],
        ],
        tick_labels=["Python", "Julia"],
        showfliers=True,
    )

    ax.set_ylabel("Coefficient of variation (%)")
    ax.set_title("Within-configuration timing variability")
    ax.grid(axis="y", alpha=0.2)

    save(fig, output, "timing_variability")

    # 6. Configuration outcomes.
    winners = pd.crosstab(
        df["operation"],
        df["winner"],
    ).reindex(
        columns=["python", "julia", "similar"],
        fill_value=0,
    )

    fig, ax = plt.subplots(figsize=(8, 4.5))

    winners.plot(
        kind="barh",
        stacked=True,
        ax=ax,
        color=["#3978c5", "#26966b", "#a0a0a0"],
    )

    ax.set_xlabel("Number of configurations")
    ax.set_title("Performance outcomes by operation")
    ax.legend(title="Outcome")

    save(fig, output, "configuration_outcomes")

    print("\nAll six benchmark figures generated.")


if __name__ == "__main__":
    main()
