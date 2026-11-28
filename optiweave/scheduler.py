
from dataclasses import dataclass
from typing import Literal
import math

from optiweave.cluster import ClusterManager, NodeResources


ExecutionMode = Literal["single", "distributed", "optimized"]
DeviceType = Literal["cpu", "gpu"]


@dataclass
class TaskAllocation:
    node_id: str
    hostname: str
    address: str
    task_count: int
    weight: float


class ResourceScheduler:

    def __init__(self, cluster: ClusterManager):
        self.cluster = cluster

    def get_eligible_nodes(
        self,
        device: DeviceType
    ) -> list[NodeResources]:

        nodes = self.cluster.discover_nodes()

        if device == "gpu":
            return [node for node in nodes if node.gpus > 0]

        if device == "cpu":
            return [node for node in nodes if node.cpus > 0]

        raise ValueError(f"Unsupported device: {device}")

    def calculate_weight(
        self,
        node: NodeResources,
        device: DeviceType
    ) -> float:

        if device == "gpu":
            return node.gpus

        return node.cpus

    def allocate(
        self,
        total_tasks: int,
        mode: ExecutionMode = "optimized",
        device: DeviceType = "cpu",
        custom_weights: dict[str, float] | None = None
    ) -> list[TaskAllocation]:

        if total_tasks <= 0:
            raise ValueError("Total tasks must be positive")

        if mode not in ("single", "distributed", "optimized"):
            raise ValueError(f"Unsupported mode: {mode}")

        nodes = self.get_eligible_nodes(device)

        if not nodes:
            raise RuntimeError(
                f"No eligible {device.upper()} nodes available"
            )

        weights = [
            custom_weights.get(
                node.node_id,
                self.calculate_weight(node, device)
            )
            if custom_weights is not None
            else self.calculate_weight(node, device)
            for node in nodes
        ]

        if any(not math.isfinite(w) or w <= 0 for w in weights):
            raise ValueError("Weights must be finite and positive")

        if mode == "single":

            index = max(
                range(len(nodes)),
                key=lambda i: weights[i]
            )

            node = nodes[index]

            return [
                TaskAllocation(
                    node_id=node.node_id,
                    hostname=node.hostname,
                    address=node.address,
                    task_count=total_tasks,
                    weight=weights[index]
                )
            ]

        if mode == "distributed":
            weights = [1.0] * len(nodes)

        total_weight = sum(weights)

        raw_allocations = [
            total_tasks * weight / total_weight
            for weight in weights
        ]

        task_counts = [
            int(value) for value in raw_allocations
        ]

        remaining = total_tasks - sum(task_counts)

        ranked_indices = sorted(
            range(len(nodes)),
            key=lambda i: raw_allocations[i] - task_counts[i],
            reverse=True
        )

        for i in ranked_indices[:remaining]:
            task_counts[i] += 1

        allocations = []

        for node, count, weight in zip(
            nodes, task_counts, weights
        ):
            if count == 0:
                continue

            allocations.append(
                TaskAllocation(
                    node_id=node.node_id,
                    hostname=node.hostname,
                    address=node.address,
                    task_count=count,
                    weight=weight
                )
            )

        return allocations

    def print_allocations(
        self,
        allocations: list[TaskAllocation]
    ):

        total_tasks = sum(
            allocation.task_count
            for allocation in allocations
        )

        print("\nOptiWeave Workload Allocation")
        print("=" * 70)

        print(
            f"{'Hostname':<24}"
            f"{'Weight':>10}"
            f"{'Tasks':>12}"
            f"{'Share':>12}"
        )

        print("-" * 70)

        for allocation in allocations:

            share = (
                allocation.task_count / total_tasks * 100
            )

            print(
                f"{allocation.hostname:<24}"
                f"{allocation.weight:>10.2f}"
                f"{allocation.task_count:>12}"
                f"{share:>11.2f}%"
            )

        print("-" * 70)
        print(f"Total allocated tasks: {total_tasks}")


if __name__ == "__main__":

    cluster = ClusterManager()
    scheduler = ResourceScheduler(cluster)

    try:
        for mode in ("single", "distributed", "optimized"):

            print(f"\nExecution mode: {mode.upper()}")

            allocations = scheduler.allocate(
                total_tasks=1000,
                mode=mode,
                device="cpu"
            )

            scheduler.print_allocations(allocations)

    finally:
        cluster.disconnect()
