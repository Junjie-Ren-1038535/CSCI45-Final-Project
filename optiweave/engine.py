
from dataclasses import dataclass, replace
import socket
import time

import ray
import torch

from ray.util.scheduling_strategies import (
    NodeAffinitySchedulingStrategy
)

from optiweave.cluster import ClusterManager
from optiweave.scheduler import ResourceScheduler
from optiweave.workload import Workload, WorkloadConfig


@dataclass
class WorkerResult:
    node_id: str
    hostname: str
    device_name: str
    tasks_completed: int
    runtime_seconds: float
    throughput: float
    cpu_threads: int


@dataclass
class ExecutionResult:
    mode: str
    workload: str
    device: str
    size: int
    total_tasks: int
    completed_tasks: int
    runtime_seconds: float
    throughput: float
    workers: list[WorkerResult]
    backend: str = "torch"
    kernel: str = "default"


@ray.remote
def execute_worker(
    config: WorkloadConfig,
    task_count: int,
    cpu_threads: int
) -> WorkerResult:

    torch.set_num_threads(cpu_threads)

    local_config = replace(
        config,
        total_tasks=task_count
    )


    if config.backend == "cuda":

        from optiweave.cuda.workload import CUDAWorkload

        workload = CUDAWorkload(local_config)

    else:

        workload = Workload(local_config)

    workload.prepare()


    if config.device == "gpu":
        device_name = torch.cuda.get_device_name(0)
    else:
        device_name = "CPU"

    # Warm-up
    for _ in range(5):
        workload.execute()

    workload.synchronize()

    start = time.perf_counter()

    for _ in range(task_count):
        workload.execute()

    workload.synchronize()

    elapsed = time.perf_counter() - start

    return WorkerResult(
        node_id=ray.get_runtime_context().get_node_id(),
        hostname=socket.gethostname(),
        device_name=device_name,
        tasks_completed=task_count,
        runtime_seconds=elapsed,
        throughput=task_count / elapsed,
        cpu_threads=cpu_threads
    )


class ExecutionEngine:

    def __init__(self, cluster: ClusterManager):

        self.cluster = cluster
        self.scheduler = ResourceScheduler(cluster)

    def run(
        self,
        config: WorkloadConfig,
        mode: str = "optimized",
        custom_weights: dict[str, float] | None = None
    ) -> ExecutionResult:

        self.cluster.connect()

        allocations = self.scheduler.allocate(
            total_tasks=config.total_tasks,
            mode=mode,
            device=config.device,
            custom_weights=custom_weights
        )

        nodes = {
            node.node_id: node
            for node in self.cluster.discover_nodes()
        }

        self.scheduler.print_allocations(allocations)

        futures = []

        start = time.perf_counter()

        for allocation in allocations:

            node = nodes[allocation.node_id]

            if config.device == "gpu":
                cpu_threads = 1
                gpu_count = 1
            else:
                cpu_threads = max(1, int(node.cpus))
                gpu_count = 0


            worker_options = {
                "num_cpus": cpu_threads,
                "num_gpus": gpu_count,
                "scheduling_strategy":
                    NodeAffinitySchedulingStrategy(
                        node_id=allocation.node_id,
                        soft=False
                    )
            }

            if config.backend == "cuda":

                from optiweave.cuda.benchmark import (
                    LIBRARY_PATH
                )

                worker_options["runtime_env"] = {
                    "env_vars": {
                        "LD_LIBRARY_PATH": LIBRARY_PATH
                    }
                }

            future = execute_worker.options(
                **worker_options
            ).remote(
                config,
                allocation.task_count,
                cpu_threads
            )

            futures.append(future)

        worker_results = ray.get(futures)

        elapsed = time.perf_counter() - start

        completed = sum(
            worker.tasks_completed
            for worker in worker_results
        )

        if completed != config.total_tasks:
            raise RuntimeError(
                f"Expected {config.total_tasks} tasks, "
                f"but completed {completed}"
            )

        return ExecutionResult(
            mode=mode,
            workload=config.name,
            device=config.device,
            size=config.size,
            total_tasks=config.total_tasks,
            completed_tasks=completed,
            runtime_seconds=elapsed,
            throughput=completed / elapsed,
            workers=worker_results,
            backend=config.backend,
            kernel=config.kernel
        )

    def print_result(self, result: ExecutionResult):

        print("\nOptiWeave Execution Results")
        print("=" * 85)

        print(f"Mode:          {result.mode}")
        print(f"Workload:      {result.workload}")
        print(f"Device:        {result.device}")
        print(f"Input size:    {result.size}")
        print(f"Total tasks:   {result.total_tasks}")
        print(f"Completed:     {result.completed_tasks}")
        print(f"Workers used:  {len(result.workers)}")
        print(f"Backend:       {result.backend}")
        print(f"Kernel:        {result.kernel}")

        print(
            f"Total runtime: "
            f"{result.runtime_seconds:.4f} seconds"
        )

        print(
            f"Throughput:    "
            f"{result.throughput:.2f} tasks/sec"
        )

        print("\nWorker Performance")
        print("-" * 85)

        print(
            f"{'Hostname':<22}"
            f"{'Threads':>9}"
            f"{'Tasks':>9}"
            f"{'Time (s)':>12}"
            f"{'Tasks/s':>12}"
        )

        for worker in result.workers:

            print(
                f"{worker.hostname:<22}"
                f"{worker.cpu_threads:>9}"
                f"{worker.tasks_completed:>9}"
                f"{worker.runtime_seconds:>12.4f}"
                f"{worker.throughput:>12.2f}"
            )

        print("=" * 85)


if __name__ == "__main__":

    cluster = ClusterManager()
    engine = ExecutionEngine(cluster)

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

    finally:
        cluster.disconnect()
