
import json
from pathlib import Path

import ray

from ray.train import ScalingConfig
from ray.train.torch import (
    TorchTrainer,
    TorchConfig
)


def benchmark_worker(config):
    import socket
    import time

    import torch
    import torch.distributed as dist

    from ray.train.torch import get_device

    rank = dist.get_rank()
    world_size = dist.get_world_size()
    device = get_device()

    results = []

    for dtype_name in ["float32", "float16"]:

        dtype = getattr(torch, dtype_name)

        for elements in config["elements"]:

            tensor = torch.zeros(
                elements,
                dtype=dtype,
                device=device
            )

            payload_bytes = (
                tensor.numel()
                * tensor.element_size()
            )

            # Warmup
            for _ in range(config["warmup"]):
                dist.all_reduce(tensor)

            torch.cuda.synchronize()
            dist.barrier()

            durations = []

            for _ in range(config["iterations"]):

                torch.cuda.synchronize()

                start = time.perf_counter()

                dist.all_reduce(
                    tensor,
                    op=dist.ReduceOp.SUM
                )

                torch.cuda.synchronize()

                durations.append(
                    time.perf_counter() - start
                )

            # Use the slower worker's elapsed time.
            timing = torch.tensor(
                durations,
                dtype=torch.float64,
                device=device
            )

            dist.all_reduce(
                timing,
                op=dist.ReduceOp.MAX
            )

            mean_seconds = timing.mean().item()

            algorithm_bandwidth = (
                payload_bytes / mean_seconds
            )

            bus_bandwidth = (
                algorithm_bandwidth
                * 2
                * (world_size - 1)
                / world_size
            )

            result = {
                "rank": rank,
                "host": socket.gethostname(),
                "gpu": torch.cuda.get_device_name(
                    device
                ),
                "dtype": dtype_name,
                "elements": elements,
                "payload_mib": (
                    payload_bytes / 1024**2
                ),
                "mean_ms": mean_seconds * 1000,
                "algorithm_bandwidth_mbps": (
                    algorithm_bandwidth * 8 / 1e6
                ),
                "bus_bandwidth_mbps": (
                    bus_bandwidth * 8 / 1e6
                )
            }

            results.append(result)

            if rank == 0:
                print(
                    json.dumps(result),
                    flush=True
                )

            del tensor, timing

    # Save results on the rank-zero worker.
    if rank == 0:
        output = Path(
            config["output_path"]
        )

        output.parent.mkdir(
            parents=True,
            exist_ok=True
        )

        output.write_text(
            json.dumps(results, indent=2)
        )

        print(
            f"Communication results: {output}",
            flush=True
        )

    dist.barrier()


def main():
    ray.init(address="auto")

    trainer = TorchTrainer(
        train_loop_per_worker=benchmark_worker,
        train_loop_config={
            "elements": [
                262144,
                1048576,
                4194304,
                8981760,
                16777216
            ],
            "warmup": 3,
            "iterations": 10,
            "output_path": (
                "/tmp/optiweave_communication.json"
            )
        },
        scaling_config=ScalingConfig(
            num_workers=2,
            use_gpu=True,
            resources_per_worker={"CPU": 2}
        ),
        torch_config=TorchConfig(
            backend="nccl",
            timeout_s=180
        )
    )

    trainer.fit()

    ray.shutdown()


if __name__ == "__main__":
    main()
