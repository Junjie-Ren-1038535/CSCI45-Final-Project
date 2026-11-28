
from dataclasses import dataclass

import ray


@dataclass
class NodeResources:
    node_id: str
    hostname: str
    address: str
    cpus: float
    gpus: float
    memory_bytes: float
    object_store_bytes: float

    @property
    def memory_gib(self) -> float:
        return self.memory_bytes / (1024 ** 3)

    @property
    def node_type(self) -> str:
        return "GPU" if self.gpus > 0 else "CPU"


class ClusterManager:

    def __init__(self, address: str = "auto"):
        self.address = address

    def connect(self):
        if not ray.is_initialized():
            ray.init(
                address=self.address,
                runtime_env={
                    "py_modules": ["./optiweave"]
                }
            )

    def disconnect(self):
        if ray.is_initialized():
            ray.shutdown()

    def discover_nodes(self) -> list[NodeResources]:
        self.connect()

        nodes = []

        for node in ray.nodes():
            if not node["Alive"]:
                continue

            resources = node.get("Resources", {})

            nodes.append(
                NodeResources(
                    node_id=node["NodeID"],
                    hostname=node.get(
                        "NodeManagerHostname", "unknown"
                    ),
                    address=node.get(
                        "NodeManagerAddress", "unknown"
                    ),
                    cpus=resources.get("CPU", 0),
                    gpus=resources.get("GPU", 0),
                    memory_bytes=resources.get("memory", 0),
                    object_store_bytes=resources.get(
                        "object_store_memory", 0
                    ),
                )
            )

        return sorted(nodes, key=lambda node: node.hostname)

    def get_cpu_nodes(self) -> list[NodeResources]:
        return [
            node for node in self.discover_nodes()
            if node.gpus == 0
        ]

    def get_gpu_nodes(self) -> list[NodeResources]:
        return [
            node for node in self.discover_nodes()
            if node.gpus > 0
        ]

    def get_total_resources(self) -> dict:
        self.connect()
        return ray.cluster_resources()

    def get_available_resources(self) -> dict:
        self.connect()
        return ray.available_resources()

    def print_summary(self):
        nodes = self.discover_nodes()

        print("\nOptiWeave Cluster Overview")
        print("=" * 85)

        print(
            f"{'Hostname':<22}"
            f"{'Address':<18}"
            f"{'Type':<8}"
            f"{'CPUs':>6}"
            f"{'GPUs':>6}"
            f"{'RAM (GiB)':>12}"
        )

        print("-" * 85)

        for node in nodes:
            print(
                f"{node.hostname:<22}"
                f"{node.address:<18}"
                f"{node.node_type:<8}"
                f"{node.cpus:>6.0f}"
                f"{node.gpus:>6.0f}"
                f"{node.memory_gib:>12.2f}"
            )

        print("-" * 85)
        print(f"Active nodes: {len(nodes)}")
        print(f"Total CPUs: {sum(n.cpus for n in nodes):.0f}")
        print(f"Total GPUs: {sum(n.gpus for n in nodes):.0f}")
        print(
            f"Total task memory: "
            f"{sum(n.memory_gib for n in nodes):.2f} GiB"
        )


if __name__ == "__main__":
    cluster = ClusterManager()

    try:
        cluster.print_summary()
    finally:
        cluster.disconnect()
