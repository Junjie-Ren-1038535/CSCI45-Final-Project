
import argparse
import csv
import statistics
import time

from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path

from optiweave.cluster import ClusterManager
from optiweave.engine import ExecutionEngine
from optiweave.profiler import PerformanceProfiler
from optiweave.workload import WorkloadConfig


def save_csv(path, rows):

    path.parent.mkdir(
        parents=True, exist_ok=True
    )

    with path.open("w", newline="") as file:

        writer = csv.DictWriter(
            file,
            fieldnames=list(rows[0].keys())
        )

        writer.writeheader()
        writer.writerows(rows)

    print(f"Results saved to: {path}")


def run_experiment(size, tasks, trials, calibration_tasks, workload="activation"):

    cluster = ClusterManager()
    engine = ExecutionEngine(cluster)
    profiler = PerformanceProfiler(engine)

    unfused_config = WorkloadConfig(
        name=workload,
        size=size,
        total_tasks=tasks,
        device="gpu",
        backend="cuda",
        kernel="unfused"
    )

    fused_config = replace(
        unfused_config,
        kernel="fused"
    )

    experiment_id = datetime.now(
        timezone.utc
    ).strftime("%Y%m%d_%H%M%S_%f")

    trial_rows = []
    worker_rows = []
    summary_rows = []

    try:

        print("\nCalibrating unfused implementation")

        start = time.perf_counter()

        unfused_weights = profiler.calibrate(
            config=unfused_config,
            tasks_per_node=calibration_tasks
        )

        unfused_calibration = (
            time.perf_counter() - start
        )

        print("\nCalibrating fused implementation")

        start = time.perf_counter()

        fused_weights = profiler.calibrate(
            config=fused_config,
            tasks_per_node=calibration_tasks
        )

        fused_calibration = (
            time.perf_counter() - start
        )

        strategies = [
            (
                "baseline",
                "single",
                unfused_config,
                unfused_weights
            ),
            (
                "distributed",
                "distributed",
                unfused_config,
                unfused_weights
            ),
            (
                "adaptive",
                "optimized",
                unfused_config,
                unfused_weights
            ),
            (
                "fully_optimized",
                "optimized",
                fused_config,
                fused_weights
            )
        ]

        results = {
            strategy[0]: []
            for strategy in strategies
        }

        print("\nWarming up all configurations")

        for label, mode, config, weights in strategies:

            engine.run(
                config=config,
                mode=mode,
                custom_weights=weights
            )

        for trial in range(trials):

            print(
                f"\nTrial {trial + 1}/{trials}"
            )

            offset = trial % len(strategies)

            order = (
                strategies[offset:]
                + strategies[:offset]
            )

            for label, mode, config, weights in order:

                print(f"\nConfiguration: {label}")

                result = engine.run(
                    config=config,
                    mode=mode,
                    custom_weights=weights
                )

                engine.print_result(result)

                results[label].append(result)

                trial_rows.append({
                    "experiment_id": experiment_id,
                    "trial": trial + 1,
                    "configuration": label,
                    "mode": mode,
                    "backend": config.backend,
                    "kernel": config.kernel,
                    "workload": config.name,
                    "size": size,
                    "tasks": tasks,
                    "completed_tasks": (
                        result.completed_tasks
                    ),
                    "workers": len(result.workers),
                    "runtime_seconds": (
                        result.runtime_seconds
                    ),
                    "throughput": result.throughput,
                    "samples_per_second": (
                        result.throughput * size
                        if config.name == "inference" else 0
                    ),
                })

                for worker in result.workers:

                    worker_rows.append({
                        "experiment_id": experiment_id,
                        "trial": trial + 1,
                        "configuration": label,
                        "kernel": config.kernel,
                        "hostname": worker.hostname,
                        "device": worker.device_name,
                        "tasks": worker.tasks_completed,
                        "runtime_seconds": (
                            worker.runtime_seconds
                        ),
                        "throughput": worker.throughput
                    })

        baseline = statistics.median(
            result.runtime_seconds
            for result in results["baseline"]
        )

        print("\nOptiWeave Combined Optimization")
        print("=" * 100)

        print(
            f"{'Configuration':<22}"
            f"{'Time (s)':>14}"
            f"{'Tasks/s':>14}"
            f"{'Speedup':>12}"
            f"{'Reduction':>14}"
        )

        print("-" * 100)

        for label, mode, config, weights in strategies:

            runtimes = [
                result.runtime_seconds
                for result in results[label]
            ]

            throughputs = [
                result.throughput
                for result in results[label]
            ]

            median_runtime = statistics.median(
                runtimes
            )

            median_throughput = statistics.median(
                throughputs
            )

            speedup = baseline / median_runtime

            reduction = (
                1 - median_runtime / baseline
            ) * 100

            calibration_seconds = (
                fused_calibration
                if config.kernel == "fused"
                else unfused_calibration
            )

            summary_rows.append({
                "experiment_id": experiment_id,
                "configuration": label,
                "mode": mode,
                "backend": config.backend,
                "kernel": config.kernel,
                "size": size,
                "tasks": tasks,
                "trials": trials,
                "median_runtime": median_runtime,
                "mean_runtime": statistics.mean(
                    runtimes
                ),
                "std_runtime": (
                    statistics.stdev(runtimes)
                    if trials > 1 else 0.0
                ),
                "min_runtime": min(runtimes),
                "max_runtime": max(runtimes),
                "median_throughput": median_throughput,
                "speedup": speedup,
                "runtime_reduction_percent": reduction,
                "calibration_seconds": (
                    calibration_seconds
                ),
                "workload": config.name,

                "samples_per_task": (
                    size if config.name == "inference" else 0
                ),

                "samples_per_second": (
                    median_throughput * size
                    if config.name == "inference" else 0
                ),
            })

            print(
                f"{label:<22}"
                f"{median_runtime:>14.4f}"
                f"{median_throughput:>14.2f}"
                f"{speedup:>11.2f}x"
                f"{reduction:>13.2f}%"
            )

        print("=" * 100)

        print(
            f"Unfused calibration: "
            f"{unfused_calibration:.4f}s"
        )

        print(
            f"Fused calibration: "
            f"{fused_calibration:.4f}s"
        )

        directory = Path(
            "results/cuda/experiments"
        )

        save_csv(
            directory / f"{experiment_id}_trials.csv",
            trial_rows
        )

        save_csv(
            directory / f"{experiment_id}_workers.csv",
            worker_rows
        )

        save_csv(
            directory / f"{experiment_id}_summary.csv",
            summary_rows
        )

    finally:

        cluster.disconnect()


def main():

    parser = argparse.ArgumentParser(
        description="OptiWeave combined CUDA experiment"
    )

    parser.add_argument(
        "--size", type=int, default=2048
    )

    parser.add_argument(
        "--tasks", type=int, default=10000
    )

    parser.add_argument(
        "--trials", type=int, default=4
    )

    parser.add_argument(
        "--calibration-tasks",
        type=int,
        default=2000
    )

    parser.add_argument(
        "--workload",
        choices=["activation", "inference"],
        default="activation"
    )

    args = parser.parse_args()

    if min(
        args.size,
        args.tasks,
        args.trials,
        args.calibration_tasks
    ) <= 0:

        parser.error(
            "All parameters must be positive"
        )

    run_experiment(
        size=args.size,
        tasks=args.tasks,
        trials=args.trials,
        calibration_tasks=args.calibration_tasks,
        workload=args.workload
    )


if __name__ == "__main__":
    main()
