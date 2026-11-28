
from optiweave.cluster import ClusterManager
from optiweave.engine import ExecutionEngine
from optiweave.workload import WorkloadConfig
from optiweave.metrics import PerformanceMetrics


def main():

    cluster = ClusterManager()
    engine = ExecutionEngine(cluster)
    metrics = PerformanceMetrics()

    config = WorkloadConfig(
        name="matmul",
        size=1024,
        total_tasks=1000,
        device="cpu"
    )

    try:

        for mode in (
            "single",
            "distributed",
            "optimized"
        ):

            result = engine.run(
                config=config,
                mode=mode
            )

            engine.print_result(result)
            metrics.add_result(result)

        metrics.print_comparison()
        metrics.save_csv()
        metrics.save_worker_csv()

    finally:
        cluster.disconnect()


if __name__ == "__main__":
    main()
