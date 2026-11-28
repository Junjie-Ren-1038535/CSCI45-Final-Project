
import argparse
import time

from optiweave.cluster import ClusterManager
from optiweave.engine import ExecutionEngine
from optiweave.workload import WorkloadConfig
from optiweave.metrics import PerformanceMetrics
from optiweave.profiler import PerformanceProfiler



def create_config(args):

    return WorkloadConfig(
        name=args.workload,
        size=args.size,
        total_tasks=args.tasks,
        device=args.device,
        backend=args.backend,
        kernel=args.kernel
    )



def cluster_command(args):

    cluster = ClusterManager()

    try:
        cluster.print_summary()

    finally:
        cluster.disconnect()




def prepare_weights(args, engine, config):

    if not args.adaptive:
        return None

    profiler = PerformanceProfiler(engine)

    start = time.perf_counter()

    weights = profiler.calibrate(
        config=config,
        tasks_per_node=args.calibration_tasks
    )

    elapsed = time.perf_counter() - start

    print(
        f"Calibration runtime: "
        f"{elapsed:.4f} seconds"
    )

    return weights





def benchmark_command(args):

    cluster = ClusterManager()
    engine = ExecutionEngine(cluster)

    try:

        config = create_config(args)

        weights = prepare_weights(
            args, engine, config
        )

        if args.warmup:

            print("\nRunning warm-up execution...")

            engine.run(
                config=config,
                mode=args.mode,
                custom_weights=weights
            )

        result = engine.run(
            config=config,
            mode=args.mode,
            custom_weights=weights
        )

        engine.print_result(result)

    finally:
        cluster.disconnect()




def compare_command(args):

    cluster = ClusterManager()
    engine = ExecutionEngine(cluster)
    metrics = PerformanceMetrics()

    modes = (
        "single",
        "distributed",
        "optimized"
    )

    try:

        config = create_config(args)

        weights = prepare_weights(
            args, engine, config
        )

        if args.warmup:

            print("\nRunning warm-up executions...")

            for mode in modes:

                engine.run(
                    config=config,
                    mode=mode,
                    custom_weights=weights
                )

        print("\nStarting measured benchmarks...")

        for mode in modes:

            result = engine.run(
                config=config,
                mode=mode,
                custom_weights=weights
            )

            engine.print_result(result)
            metrics.add_result(result)

        metrics.print_comparison()

        if not args.no_save:

            metrics.save_csv(
                filename=args.output
            )

            metrics.save_worker_csv(
                filename=args.worker_output
            )

    finally:
        cluster.disconnect()




def add_workload_arguments(parser):

    parser.add_argument(
        "--workload",
        choices=[
            "matmul",
            "preprocessing",
            "inference",
            "activation"
        ],
        default="matmul",
        help="Workload to execute"
    )

    parser.add_argument(
        "--device",
        choices=["cpu", "gpu"],
        default="cpu",
        help="Execution device"
    )

    parser.add_argument(
        "--backend",
        choices=["torch", "cuda"],
        default="torch",
        help="Computation backend"
    )

    parser.add_argument(
        "--kernel",
        choices=[
            "default",
            "naive",
            "tiled",
            "cupy",
            "unfused",
            "fused"
        ],
        default="default",
        help="CUDA kernel implementation"
    )

    parser.add_argument(
        "--size",
        type=int,
        default=1024,
        help="Workload input size"
    )

    parser.add_argument(
        "--tasks",
        type=int,
        default=1000,
        help="Total number of tasks"
    )

    parser.add_argument(
        "--adaptive",
        action="store_true",
        help="Enable performance-weighted scheduling"
    )

    parser.add_argument(
        "--calibration-tasks",
        type=int,
        default=500,
        help="Calibration tasks per worker"
    )

    parser.add_argument(
        "--warmup",
        action="store_true",
        help="Warm up before measurement"
    )


def main():

    parser = argparse.ArgumentParser(
        prog="optiweave",
        description=(
            "OptiWeave: Resource-aware "
            "distributed workload execution"
        )
    )

    subparsers = parser.add_subparsers(
        dest="command",
        required=True
    )

    # Cluster command

    cluster_parser = subparsers.add_parser(
        "cluster",
        help="Display cluster resources"
    )

    cluster_parser.set_defaults(
        func=cluster_command
    )

    # Benchmark command

    benchmark_parser = subparsers.add_parser(
        "benchmark",
        help="Execute a workload benchmark"
    )

    add_workload_arguments(benchmark_parser)

    benchmark_parser.add_argument(
        "--mode",
        choices=[
            "single",
            "distributed",
            "optimized"
        ],
        default="optimized",
        help="Scheduling strategy"
    )

    benchmark_parser.set_defaults(
        func=benchmark_command
    )

    # Compare command

    compare_parser = subparsers.add_parser(
        "compare",
        help="Compare scheduling strategies"
    )

    add_workload_arguments(compare_parser)

    compare_parser.add_argument(
        "--output",
        default="results/optiweave_benchmarks_v2.csv",
        help="Benchmark CSV output path"
    )

    compare_parser.add_argument(
        "--worker-output",
        default="results/optiweave_workers_v2.csv",
        help="Worker CSV output path"
    )

    compare_parser.add_argument(
        "--no-save",
        action="store_true",
        help="Do not save results to CSV"
    )

    compare_parser.set_defaults(
        func=compare_command
    )

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
