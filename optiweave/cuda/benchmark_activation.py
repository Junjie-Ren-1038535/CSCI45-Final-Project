
import argparse
import csv
import socket
import statistics

from datetime import datetime, timezone
from pathlib import Path

import ray

from ray.util.scheduling_strategies import (
    NodeAffinitySchedulingStrategy
)

from optiweave.cluster import ClusterManager
from optiweave.cuda.benchmark import LIBRARY_PATH


@ray.remote(num_cpus=1, num_gpus=1)
def benchmark_activation(shapes, iterations, warmup):

    import cupy as cp

    from optiweave.cuda.backend import CUDABackend

    backend = CUDABackend()

    hostname = socket.gethostname()
    gpu_name = backend.device_name()

    rng = cp.random.RandomState(42)

    results = []

    for rows, cols in shapes:

        X = rng.standard_normal(
            (rows, cols), dtype=cp.float32
        )

        bias = rng.standard_normal(
            cols, dtype=cp.float32
        )

        output = cp.empty_like(X)
        workspace = cp.empty_like(X)

        reference = cp.maximum(
            X + bias, cp.float32(0)
        )

        methods = ["unfused", "fused"]

        measurements = {
            method: [] for method in methods
        }

        errors = {}

        # Correctness validation and warmup
        for method in methods:

            backend.activation(
                X,
                bias,
                method=method,
                out=output,
                workspace=workspace
            )

            backend.synchronize()

            max_error = float(
                cp.max(cp.abs(output - reference))
            )

            correct = bool(
                cp.allclose(
                    output,
                    reference,
                    rtol=1e-6,
                    atol=1e-6
                )
            )

            if not correct:
                raise RuntimeError(
                    f"{method} failed on {gpu_name}, "
                    f"shape={rows}x{cols}"
                )

            errors[method] = max_error

            for _ in range(warmup):

                backend.activation(
                    X,
                    bias,
                    method=method,
                    out=output,
                    workspace=workspace
                )

            backend.synchronize()

        # Alternate execution order
        for iteration in range(iterations):

            order = (
                methods
                if iteration % 2 == 0
                else methods[::-1]
            )

            for method in order:

                start = cp.cuda.Event()
                end = cp.cuda.Event()

                start.record()

                backend.activation(
                    X,
                    bias,
                    method=method,
                    out=output,
                    workspace=workspace
                )

                end.record()
                end.synchronize()

                elapsed_ms = cp.cuda.get_elapsed_time(
                    start, end
                )

                measurements[method].append(
                    elapsed_ms
                )

        baseline = statistics.median(
            measurements["unfused"]
        )

        elements = rows * cols

        for method in methods:

            timings = measurements[method]

            median_ms = statistics.median(timings)

            traffic_bytes = elements * (
                8 if method == "fused" else 16
            )

            effective_bandwidth = (
                traffic_bytes
                / (median_ms / 1000)
                / 1e9
            )

            results.append({
                "hostname": hostname,
                "gpu": gpu_name,
                "compute_capability": (
                    cp.cuda.Device(0).compute_capability
                ),
                "rows": rows,
                "cols": cols,
                "elements": elements,
                "method": method,
                "iterations": iterations,
                "median_ms": median_ms,
                "mean_ms": statistics.mean(timings),
                "min_ms": min(timings),
                "max_ms": max(timings),
                "std_ms": (
                    statistics.stdev(timings)
                    if iterations > 1 else 0.0
                ),
                "elements_per_second": (
                    elements / (median_ms / 1000)
                ),
                "estimated_traffic_bytes": traffic_bytes,
                "effective_bandwidth_gbps": (
                    effective_bandwidth
                ),
                "intermediate_bytes_required": (
                    elements * 4
                    if method == "unfused" else 0
                ),
                "speedup": baseline / median_ms,
                "runtime_reduction_percent": (
                    1 - median_ms / baseline
                ) * 100,
                "max_absolute_error": errors[method],
                "correct": True
            })

    return results


def save_results(results):

    timestamp = datetime.now(
        timezone.utc
    ).strftime("%Y%m%d_%H%M%S_%f")

    path = Path(
        f"results/cuda/{timestamp}_activation.csv"
    )

    path.parent.mkdir(
        parents=True, exist_ok=True
    )

    with path.open("w", newline="") as file:

        writer = csv.DictWriter(
            file,
            fieldnames=list(results[0].keys())
        )

        writer.writeheader()
        writer.writerows(results)

    print(f"\nResults saved to: {path}")


def print_results(results):

    print("\nOptiWeave CUDA Activation Benchmark")
    print("=" * 115)

    print(
        f"{'GPU':<26}"
        f"{'Shape':>14}"
        f"{'Method':>12}"
        f"{'Time (ms)':>14}"
        f"{'GB/s*':>12}"
        f"{'Speedup':>12}"
        f"{'Reduction':>13}"
        f"{'Correct':>12}"
    )

    print("-" * 115)

    for result in results:

        shape = (
            f"{result['rows']}x{result['cols']}"
        )

        print(
            f"{result['gpu']:<26}"
            f"{shape:>14}"
            f"{result['method']:>12}"
            f"{result['median_ms']:>14.4f}"
            f"{result['effective_bandwidth_gbps']:>12.2f}"
            f"{result['speedup']:>11.2f}x"
            f"{result['runtime_reduction_percent']:>12.2f}%"
            f"{'PASS':>12}"
        )

    print("=" * 115)
    print("* GB/s is estimated effective tensor bandwidth.")


def parse_shape(value):

    try:

        rows, cols = map(
            int, value.lower().split("x")
        )

        if rows <= 0 or cols <= 0:
            raise ValueError

        return rows, cols

    except ValueError:

        raise argparse.ArgumentTypeError(
            "Shape must use ROWSxCOLS format"
        )


def main():

    parser = argparse.ArgumentParser(
        description="OptiWeave fused activation benchmark"
    )

    parser.add_argument(
        "--shapes",
        nargs="+",
        type=parse_shape,
        default=[
            (256, 256),
            (1024, 512),
            (4096, 1024),
            (8192, 2048),
            (16384, 2048)
        ]
    )

    parser.add_argument(
        "--iterations",
        type=int,
        default=50
    )

    parser.add_argument(
        "--warmup",
        type=int,
        default=10
    )

    args = parser.parse_args()

    if args.iterations <= 0 or args.warmup < 0:
        parser.error("Invalid benchmark parameters")

    cluster = ClusterManager()

    try:

        cluster.connect()

        nodes = cluster.get_gpu_nodes()

        if not nodes:
            raise RuntimeError("No GPU nodes available")

        futures = []

        for node in nodes:

            print(
                f"Dispatching activation benchmark "
                f"to {node.hostname}"
            )

            future = benchmark_activation.options(
                scheduling_strategy=(
                    NodeAffinitySchedulingStrategy(
                        node_id=node.node_id,
                        soft=False
                    )
                ),
                runtime_env={
                    "env_vars": {
                        "LD_LIBRARY_PATH": LIBRARY_PATH
                    }
                }
            ).remote(
                args.shapes,
                args.iterations,
                args.warmup
            )

            futures.append(future)

        worker_results = ray.get(futures)

        results = [
            result
            for worker in worker_results
            for result in worker
        ]

        print_results(results)
        save_results(results)

    finally:

        cluster.disconnect()


if __name__ == "__main__":
    main()
