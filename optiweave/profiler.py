
from dataclasses import replace

from optiweave.engine import ExecutionEngine
from optiweave.workload import WorkloadConfig


class PerformanceProfiler:

    def __init__(self, engine: ExecutionEngine):

        self.engine = engine
        self.weights: dict[str, float] = {}

    def calibrate(
        self,
        config: WorkloadConfig,
        tasks_per_node: int = 500
    ) -> dict[str, float]:

        if tasks_per_node <= 0:
            raise ValueError(
                "Calibration tasks must be positive"
            )

        nodes = self.engine.scheduler.get_eligible_nodes(
            config.device
        )

        if not nodes:
            raise RuntimeError(
                f"No eligible {config.device} nodes"
            )

        calibration_config = replace(
            config,
            total_tasks=tasks_per_node * len(nodes)
        )

        print("\nOptiWeave Hardware Calibration")
        print("=" * 70)
        print(f"Workload:       {config.name}")
        print(f"Device:         {config.device}")
        print(f"Input size:     {config.size}")
        print(f"Eligible nodes: {len(nodes)}")
        print(f"Tasks per node: {tasks_per_node}")
        print("=" * 70)

        result = self.engine.run(
            config=calibration_config,
            mode="distributed"
        )

        self.weights = {
            worker.node_id: worker.throughput
            for worker in result.workers
        }

        expected_nodes = {
            node.node_id for node in nodes
        }

        if set(self.weights) != expected_nodes:
            raise RuntimeError(
                "Calibration did not cover all eligible nodes"
            )

        self.print_profile(result)

        return self.weights.copy()

    def print_profile(self, result):

        total_throughput = sum(
            self.weights.values()
        )

        print("\nOptiWeave Performance Profile")
        print("=" * 85)

        print(
            f"{'Hostname':<22}"
            f"{'Device':<28}"
            f"{'Tasks/s':>12}"
            f"{'Weight share':>16}"
        )

        print("-" * 85)

        for worker in sorted(
            result.workers,
            key=lambda item: item.throughput,
            reverse=True
        ):

            share = (
                worker.throughput
                / total_throughput
            ) * 100

            print(
                f"{worker.hostname:<22}"
                f"{worker.device_name:<28}"
                f"{worker.throughput:>12.2f}"
                f"{share:>15.2f}%"
            )

        print("=" * 85)

        print(
            f"Combined measured worker throughput: "
            f"{total_throughput:.2f} tasks/sec"
        )

        print(
            "Calibration completed successfully."
        )
