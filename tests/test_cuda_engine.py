
from optiweave.cluster import ClusterManager
from optiweave.engine import ExecutionEngine
from optiweave.workload import WorkloadConfig
from optiweave.profiler import PerformanceProfiler


def main():

    cluster = ClusterManager()

    engine = ExecutionEngine(cluster)

    try:

        config = WorkloadConfig(
            name="activation",
            size=2048,
            total_tasks=10000,
            device="gpu",
            backend="cuda",
            kernel="fused"
        )

        profiler = PerformanceProfiler(engine)

        weights = profiler.calibrate(
            config=config,
            tasks_per_node=2000
        )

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

    finally:

        cluster.disconnect()


if __name__ == "__main__":
    main()
