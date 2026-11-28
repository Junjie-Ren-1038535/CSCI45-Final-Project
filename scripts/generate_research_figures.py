import json
from pathlib import Path
from collections import defaultdict

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.ticker import StrMethodFormatter
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results" / "llm"
OUTPUT = ROOT / "docs" / "figures"

OUTPUT.mkdir(parents=True, exist_ok=True)

BLUE = "#2563eb"
GREEN = "#059669"
ORANGE = "#ea580c"
GRAY = "#64748b"
PURPLE = "#7c3aed"

plt.rcParams.update({
    "figure.figsize": (9, 5.5),
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.titleweight": "bold",
    "axes.titlesize": 15,
    "axes.labelsize": 11,
    "font.size": 10,
    "legend.frameon": False,
    "axes.axisbelow": True,
})


def load(name):
    return json.loads((RESULTS / name).read_text())


def save(fig, name):
    fig.tight_layout()

    for extension in ("png", "svg"):
        path = OUTPUT / f"{name}.{extension}"

        fig.savefig(
            path,
            dpi=300,
            bbox_inches="tight",
        )

    plt.close(fig)
    print(f"CREATED: {name}")


def bar_chart(
    labels,
    values,
    title,
    ylabel,
    name,
    colors=None,
    errors=None,
    decimals=0,
):
    fig, ax = plt.subplots()

    bars = ax.bar(
        labels,
        values,
        color=colors or BLUE,
        width=0.62,
        yerr=errors,
        capsize=5 if errors is not None else 0,
    )

    ax.set_title(title, pad=18)
    ax.set_ylabel(ylabel)
    ax.grid(axis="y", alpha=0.2)

    maximum = max(
        value + error
        for value, error in zip(
            values,
            errors if errors is not None
            else [0] * len(values),
        )
    )

    ax.set_ylim(0, maximum * 1.20)

    ax.bar_label(
        bars,
        labels=[
            f"{value:,.{decimals}f}"
            for value in values
        ],
        padding=7,
    )

    save(fig, name)


def line_chart(
    x,
    series,
    title,
    xlabel,
    ylabel,
    name,
    log_x=False,
):
    fig, ax = plt.subplots()

    for label, values, color in series:
        ax.plot(
            x,
            values,
            marker="o",
            linewidth=2,
            markersize=5,
            label=label,
            color=color,
        )

    ax.set_title(title, pad=18)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.grid(alpha=0.2)

    if log_x:
        ax.set_xscale("log", base=2)
        ax.set_xticks(x)
        ax.set_xticklabels([f"{v:,}" for v in x])

    if len(series) > 1:
        ax.legend()

    save(fig, name)


# 1. Distributed training optimization

training = load("training_comparison.json")

bar_chart(
    [
        row["experiment"].replace("_", "\n")
        for row in training
    ],
    [
        row["tokens_per_second"]
        for row in training
    ],
    "Distributed Training Throughput",
    "Tokens per second",
    "01_distributed_training",
    colors=[GRAY, GRAY, ORANGE, BLUE, GREEN],
)


# 2. Repeated large-batch benchmarks

report = load("final_benchmark_report.json")
repeated = report["repeated_benchmarks"]

labels = [
    row["experiment"].replace("_", "\n")
    for row in repeated
]

bar_chart(
    labels,
    [
        row["mean_tokens_per_second"]
        for row in repeated
    ],
    "Repeated Large-Batch Training Benchmarks",
    "Mean tokens per second",
    "02_repeated_gpu_benchmarks",
    colors=[GRAY, BLUE, GREEN],
    errors=[
        row["standard_deviation"]
        for row in repeated
    ],
)


# 3. Communication latency

communication = load("communication_benchmark.json")
groups = defaultdict(lambda: defaultdict(list))

for row in communication:
    groups[row["dtype"]][row["elements"]].append(
        row["mean_ms"]
    )

fig, ax = plt.subplots()

for index, (dtype, measurements) in enumerate(
    sorted(groups.items())
):
    sizes = sorted(measurements)

    ax.plot(
        sizes,
        [
            np.mean(measurements[size])
            for size in sizes
        ],
        marker="o",
        linewidth=2,
        label=dtype,
        color=[BLUE, GREEN][index % 2],
    )

ax.set_title("NCCL All-Reduce Communication Latency")
ax.set_xlabel("Number of elements")
ax.set_ylabel("Mean latency (ms)")
ax.set_xscale("log", base=2)
ax.set_yscale("log")
ax.grid(alpha=0.2)
ax.legend()

save(fig, "03_communication_latency")


# 4. GPU hardware calibration

calibration = load("train_calibration.json")
gpu_groups = defaultdict(list)

for row in calibration:
    gpu_groups[row["gpu"]].append(row)

fig, ax = plt.subplots()

for index, (gpu, rows) in enumerate(
    sorted(gpu_groups.items())
):
    rows = sorted(
        rows,
        key=lambda row: row["batch_size"],
    )

    ax.plot(
        [row["batch_size"] for row in rows],
        [row["tokens_per_second"] for row in rows],
        marker="o",
        linewidth=2,
        color=[BLUE, ORANGE][index % 2],
        label=gpu,
    )

ax.set_title("GPU Throughput Calibration")
ax.set_xlabel("Local batch size")
ax.set_ylabel("Tokens per second")
ax.set_xscale("log", base=2)
ax.set_xticks([1, 2, 4, 8, 16, 32])
ax.set_xticklabels([1, 2, 4, 8, 16, 32])
ax.grid(alpha=0.2)
ax.legend()

save(fig, "04_gpu_calibration")


# 5. Batch-size throughput

convergence = sorted(
    load("convergence_comparison.json"),
    key=lambda row: row["batch_size"],
)

batches = [
    row["batch_size"]
    for row in convergence
]

line_chart(
    batches,
    [(
        "Throughput",
        [
            row["summary"]["tokens_per_second"]
            for row in convergence
        ],
        BLUE,
    )],
    "Training Throughput by Global Batch Size",
    "Global batch size",
    "Tokens per second",
    "05_batch_throughput",
    log_x=True,
)


# 6. Batch-size convergence

line_chart(
    batches,
    [(
        "Validation loss",
        [
            row["summary"]["final_validation_loss"]
            for row in convergence
        ],
        ORANGE,
    )],
    "Convergence Under a Fixed Token Budget",
    "Global batch size",
    "Final validation loss",
    "06_batch_convergence",
    log_x=True,
)


# 7. Production pretraining history

production = load("production_2b/metrics.json")
history = production["history"]
validation = production["validation_history"]

tokens_by_step = {
    row["step"]: row["tokens_seen"]
    for row in history
}

tokens_by_step[0] = 0

fig, ax = plt.subplots()

window = 250

losses = np.array([
    row["loss"]
    for row in history
])

tokens = np.array([
    row["tokens_seen"]
    for row in history
]) / 1e9

smoothed = np.convolve(
    losses,
    np.ones(window) / window,
    mode="valid",
)

ax.plot(
    tokens[window - 1:],
    smoothed,
    label="Training loss (250-step mean)",
    color=BLUE,
    linewidth=1.5,
)

ax.plot(
    [
        tokens_by_step[row["step"]] / 1e9
        for row in validation
    ],
    [
        row["validation_loss"]
        for row in validation
    ],
    label="Validation loss",
    color=ORANGE,
    linewidth=2,
)

ax.axvline(
    1.000013824,
    color=GRAY,
    linestyle="--",
    label="Training continuation",
)

ax.set_title("OptiWeave GPT Pretraining Progress")
ax.set_xlabel("Cumulative training tokens (billions)")
ax.set_ylabel("Loss")
ax.grid(alpha=0.2)
ax.legend()

save(fig, "07_pretraining_history")


# 8. Pretraining perplexity

base_1b = load("production_1b/metrics.json")
base_2b = production

bar_chart(
    ["1B pretraining", "2B pretraining"],
    [
        base_1b["summary"]["final_perplexity"],
        base_2b["summary"]["final_perplexity"],
    ],
    "Pretraining Validation Perplexity",
    "Perplexity (lower is better)",
    "08_pretraining_perplexity",
    colors=[GRAY, BLUE],
    decimals=2,
)


# 9. Instruction fine-tuning convergence

sft_1b = load("sft/instruction_sft/metrics.json")
sft_2b = load("sft/instruction_sft_2b/metrics.json")

fig, ax = plt.subplots()

for label, data, color in [
    ("1B pretrained model", sft_1b, BLUE),
    ("2B pretrained model", sft_2b, GREEN),
]:
    rows = data["validation_history"]

    ax.plot(
        [row["step"] for row in rows],
        [row["validation_loss"] for row in rows],
        marker="o",
        linewidth=2,
        label=label,
        color=color,
    )

ax.set_title("Instruction Fine-Tuning Convergence")
ax.set_xlabel("Optimization step")
ax.set_ylabel("Instruction validation loss")
ax.grid(alpha=0.2)
ax.legend()

save(fig, "09_instruction_convergence")


# 10. Dynamic padding

summary = sft_2b["summary"]

bar_chart(
    ["Fixed-length padding", "Dynamic trimming"],
    [
        summary["fixed_padding_positions"] / 1e6,
        summary["processed_positions"] / 1e6,
    ],
    "Processed Token Positions During Fine-Tuning",
    "Million token positions",
    "10_dynamic_padding",
    colors=[GRAY, GREEN],
    decimals=2,
)


# 11. Inference latency

qa = load("sft/final_qa_comparison.json")

model_keys = [
    "base_1b",
    "base_2b",
    "sft_1b",
    "sft_2b",
]

model_labels = [
    "Base 1B",
    "Base 2B",
    "SFT 1B",
    "SFT 2B",
]

model_summaries = [
    qa["models"][key]["summary"]
    for key in model_keys
]

bar_chart(
    model_labels,
    [
        row["median_generation_seconds"] * 1000
        for row in model_summaries
    ],
    "Median CPU Generation Latency",
    "Milliseconds",
    "11_inference_latency",
    colors=[GRAY, BLUE, PURPLE, GREEN],
)


# 12. Natural response termination

bar_chart(
    model_labels,
    [
        row["eos_rate"] * 100
        for row in model_summaries
    ],
    "Natural Response Termination Rate",
    "EOS rate (%)",
    "12_response_termination",
    colors=[GRAY, BLUE, PURPLE, GREEN],
    decimals=1,
)

print("\nResearch visualization completed.")
print(f"Output directory: {OUTPUT}")
