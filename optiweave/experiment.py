
import argparse
import csv
import statistics
import time

from datetime import datetime, timezone
from pathlib import Path

from optiweave.cluster import ClusterManager
from optiweave.engine import ExecutionEngine
from optiweave.workload import WorkloadConfig
from optiweave.profiler import PerformanceProfiler
from optiweave.metrics import PerformanceMetrics


def run_experiment(config, trials, calibration_tasks):

    cluster = ClusterManager()
    engine = ExecutionEngine(cluster)
    profiler = PerformanceProfiler(engine)

    modes = [
        "single",
        "distributed",
        "optimized"
    ]

    results = {
        mode: [] for mode in modes
    }

    experiment_id = datetime.now(
        timezone.utc
    ).strftime("%Y%m%d_%H%M%S_%f")

    try:

        start = time.perf_counter()

        weights = profiler.calibrate(
            config=config,
            tasks_per_node=calibration_tasks
        )

        calibration_seconds = (
            time.perf_counter() - start
        )

        print(
            f"\nCalibration time: "
            f"{calibration_seconds:.4f}s"
        )

        print("\nWarming up execution strategies...")

        for mode in modes:

            engine.run(
                config=config,
                mode=mode,
                custom_weights=weights
            )

        for trial in range(trials):

            print(
                f"\nExperiment trial "
                f"{trial + 1}/{trials}"
            )

            offset = trial % len(modes)

            execution_order = (
                modes[offset:] + modes[:offset]
            )

            metrics = PerformanceMetrics()

            for mode in execution_order:

                result = engine.run(
                    config=config,
                    mode=mode,
                    custom_weights=weights
                )

                results[mode].append(result)

                metrics.add_result(result)

                engine.print_result(result)

            metrics.print_comparison()

            metrics.save_csv(
                f"results/experiments/"
                f"{experiment_id}_trials.csv"
            )

            metrics.save_worker_csv(
                f"results/experiments/"
                f"{experiment_id}_workers.csv"
            )

        baseline = statistics.median(
            result.runtime_seconds
            for result in results["single"]
        )

        summary = []

        for mode in modes:

            runtimes = [
                result.runtime_seconds
                for result in results[mode]
            ]

            throughputs = [
                result.throughput
                for result in results[mode]
            ]

            median_runtime = statistics.median(
                runtimes
            )

            summary.append({
                "experiment_id": experiment_id,
                "workload": config.name,
                "device": config.device,
                "size": config.size,
                "tasks": config.total_tasks,
                "mode": mode,
                "trials": trials,
                "calibration_seconds": calibration_seconds,
                "median_runtime": median_runtime,
                "mean_runtime": statistics.mean(runtimes),
                "std_runtime": statistics.stdev(runtimes)
                    if trials > 1 else 0.0,
                "min_runtime": min(runtimes),
                "max_runtime": max(runtimes),
                "median_throughput": statistics.median(
                    throughputs
                ),
                "speedup": baseline / median_runtime
            })

        print("\nOptiWeave Experiment Summary")
        print("=" * 85)

        print(
            f"{'Mode':<16}"
            f"{'Median (s)':>14}"
            f"{'Std Dev':>12}"
            f"{'Tasks/s':>14}"
            f"{'Speedup':>12}"
        )

        print("-" * 85)

        for row in summary:

            print(
                f"{row['mode']:<16}"
                f"{row['median_runtime']:>14.4f}"
                f"{row['std_runtime']:>12.4f}"
                f"{row['median_throughput']:>14.2f}"
                f"{row['speedup']:>11.2f}x"
            )

        print("=" * 85)

        path = Path(
            f"results/experiments/"
            f"{experiment_id}_summary.csv"
        )

        path.parent.mkdir(
            parents=True,
            exist_ok=True
        )

        with path.open("w", newline="") as file:

            writer = csv.DictWriter(
                file,
                fieldnames=list(summary[0].keys())
            )

            writer.writeheader()
            writer.writerows(summary)

        print(f"Experiment summary saved to {path}")

    finally:
        cluster.disconnect()


def main():

    parser = argparse.ArgumentParser(
        description="OptiWeave Experiment Runner"
    )

    parser.add_argument(
        "--device",
        choices=["cpu", "gpu"],
        default="gpu"
    )

    parser.add_argument(
        "--workload",
        choices=[
            "matmul",
            "preprocessing",
            "inference"
        ],
        default="matmul"
    )

    parser.add_argument(
        "--size",
        type=int,
        default=1024
    )

    parser.add_argument(
        "--tasks",
        type=int,
        default=10000
    )

    parser.add_argument(
        "--trials",
        type=int,
        default=3
    )

    parser.add_argument(
        "--calibration-tasks",
        type=int,
        default=2000
    )

    args = parser.parse_args()

    if args.trials < 1:
        parser.error("Trials must be positive")

    config = WorkloadConfig(
        name=args.workload,
        size=args.size,
        total_tasks=args.tasks,
        device=args.device
    )

    run_experiment(
        config=config,
        trials=args.trials,
        calibration_tasks=args.calibration_tasks
    )


if __name__ == "__main__":
    main()
