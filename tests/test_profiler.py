
from optiweave.cluster import ClusterManager
from optiweave.engine import ExecutionEngine
from optiweave.workload import WorkloadConfig
from optiweave.profiler import PerformanceProfiler
from optiweave.metrics import PerformanceMetrics


def main():

    cluster = ClusterManager()
    engine = ExecutionEngine(cluster)
    profiler = PerformanceProfiler(engine)
    metrics = PerformanceMetrics()

    config = WorkloadConfig(
        name="matmul",
        size=1024,
        total_tasks=10000,
        device="gpu"
    )

    try:

        # Measure hardware performance.
        weights = profiler.calibrate(
            config=config,
            tasks_per_node=2000
        )

        # Warm up each execution strategy.
        for mode in (
            "single",
            "distributed",
            "optimized"
        ):

            engine.run(
                config=config,
                mode=mode,
                custom_weights=weights
            )

        # Run measured benchmarks.
        for mode in (
            "single",
            "distributed",
            "optimized"
        ):

            result = engine.run(
                config=config,
                mode=mode,
                custom_weights=weights
            )

            engine.print_result(result)
            metrics.add_result(result)

        metrics.print_comparison()

        metrics.save_csv(
            "results/adaptive_gpu_benchmarks.csv"
        )

        metrics.save_worker_csv(
            "results/adaptive_gpu_workers.csv"
        )

    finally:
        cluster.disconnect()


if __name__ == "__main__":
    main()
