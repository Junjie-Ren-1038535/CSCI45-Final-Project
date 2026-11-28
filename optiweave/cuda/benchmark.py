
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


CUDA_LIB_PATH = (
    "/home/a/ml-venv/lib/python3.11/"
    "site-packages/nvidia"
)

CUDA_LIBRARIES = [
    "cuda_runtime",
    "cuda_nvrtc",
    "cublas",
    "cufft",
    "curand",
    "cusolver",
    "cusparse",
    "cudnn",
    "nccl"
]

LIBRARY_PATH = ":".join(
    f"{CUDA_LIB_PATH}/{library}/lib"
    for library in CUDA_LIBRARIES
)


@ray.remote(num_cpus=1, num_gpus=1)
def benchmark_gpu(sizes, iterations, warmup):

    import cupy as cp

    from optiweave.cuda.backend import CUDABackend

    backend = CUDABackend()

    hostname = socket.gethostname()
    gpu_name = backend.device_name()

    rng = cp.random.RandomState(42)

    results = []

    for size in sizes:

        A = rng.random_sample(
            (size, size), dtype=cp.float32
        )

        B = rng.random_sample(
            (size, size), dtype=cp.float32
        )

        C = cp.empty_like(A)

        reference = A @ B

        methods = ["naive", "tiled", "cupy"]

        measurements = {
            method: [] for method in methods
        }

        errors = {}

        # Correctness and warmup
        for method in methods:

            backend.matmul(
                A, B, method=method, out=C
            )

            backend.synchronize()

            max_error = float(
                cp.max(cp.abs(C - reference))
            )

            correct = bool(
                cp.allclose(
                    C,
                    reference,
                    rtol=1e-4,
                    atol=1e-3
                )
            )

            if not correct:
                raise RuntimeError(
                    f"{method} failed correctness "
                    f"on {gpu_name}, size={size}"
                )

            errors[method] = max_error

            for _ in range(warmup):

                backend.matmul(
                    A, B, method=method, out=C
                )

            backend.synchronize()

        # Rotate execution order between iterations
        for iteration in range(iterations):

            offset = iteration % len(methods)

            order = (
                methods[offset:] + methods[:offset]
            )

            for method in order:

                start = cp.cuda.Event()
                end = cp.cuda.Event()

                start.record()

                backend.matmul(
                    A, B, method=method, out=C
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
            measurements["naive"]
        )

        for method in methods:

            timings = measurements[method]

            median_ms = statistics.median(timings)

            gflops = (
                2 * size ** 3
                / (median_ms / 1000)
                / 1e9
            )

            results.append({
                "hostname": hostname,
                "gpu": gpu_name,
                "compute_capability": (
                    cp.cuda.Device(0).compute_capability
                ),
                "size": size,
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
                "gflops": gflops,
                "speedup": baseline / median_ms,
                "max_absolute_error": errors[method],
                "correct": True
            })

    return results


def save_results(results):

    timestamp = datetime.now(
        timezone.utc
    ).strftime("%Y%m%d_%H%M%S_%f")

    path = Path(
        f"results/cuda/{timestamp}_matmul.csv"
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

    print("\nOptiWeave CUDA Benchmark")
    print("=" * 105)

    print(
        f"{'GPU':<26}"
        f"{'Size':>8}"
        f"{'Method':>10}"
        f"{'Time (ms)':>14}"
        f"{'GFLOPS':>12}"
        f"{'Speedup':>12}"
        f"{'Correct':>12}"
    )

    print("-" * 105)

    for result in results:

        print(
            f"{result['gpu']:<26}"
            f"{result['size']:>8}"
            f"{result['method']:>10}"
            f"{result['median_ms']:>14.4f}"
            f"{result['gflops']:>12.2f}"
            f"{result['speedup']:>11.2f}x"
            f"{'PASS':>12}"
        )

    print("=" * 105)


def main():

    parser = argparse.ArgumentParser(
        description="OptiWeave CUDA benchmarks"
    )

    parser.add_argument(
        "--sizes",
        nargs="+",
        type=int,
        default=[256, 512, 1024, 2048]
    )

    parser.add_argument(
        "--iterations",
        type=int,
        default=30
    )

    parser.add_argument(
        "--warmup",
        type=int,
        default=5
    )

    args = parser.parse_args()

    if (
        any(size <= 0 for size in args.sizes)
        or args.iterations <= 0
        or args.warmup < 0
    ):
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
                f"Dispatching CUDA benchmark "
                f"to {node.hostname}"
            )

            future = benchmark_gpu.options(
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
                args.sizes,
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
