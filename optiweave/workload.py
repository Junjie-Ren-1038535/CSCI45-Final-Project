
from dataclasses import dataclass
from typing import Literal

import torch


WorkloadType = Literal[
    "matmul",
    "preprocessing",
    "inference",
    "activation"
]


@dataclass
class WorkloadConfig:
    name: WorkloadType = "matmul"
    size: int = 1024
    total_tasks: int = 100
    device: str = "cpu"
    seed: int = 42
    backend: str = "torch"
    kernel: str = "default"

    def __post_init__(self):
        if self.size <= 0:
            raise ValueError("Size must be positive")

        if self.total_tasks <= 0:
            raise ValueError("Total tasks must be positive")

        if self.name not in (
            "matmul", "preprocessing", "inference", "activation"
        ):
            raise ValueError(
                f"Unsupported workload: {self.name}"
            )

        if self.device not in ("cpu", "gpu"):
            raise ValueError(
                f"Unsupported device: {self.device}"
            )

        if self.backend not in ("torch", "cuda"):
            raise ValueError("Invalid backend")

        if self.backend == "cuda":

            if self.device != "gpu":
                raise ValueError(
                    "CUDA backend requires a GPU"
                )

            supported = {
                "matmul": (
                    "default", "naive", "tiled", "cupy"
                ),
                "activation": (
                    "default", "unfused", "fused"
                ),
                "inference": (
                    "default", "unfused", "fused"
                )
            }

            if self.name not in supported:
                raise ValueError(
                    "Unsupported CUDA workload"
                )

            if self.kernel not in supported[self.name]:
                raise ValueError(
                    "Unsupported CUDA kernel"
                )

        else:

            if self.name == "activation":
                raise ValueError(
                    "Activation requires the CUDA backend"
                )

            if self.kernel != "default":
                raise ValueError(
                    "Custom kernels require the CUDA backend"
                )



class Workload:

    def __init__(self, config: WorkloadConfig):
        self.config = config

        self.device = torch.device(
            "cuda" if config.device == "gpu" else "cpu"
        )

        if (
            self.device.type == "cuda"
            and not torch.cuda.is_available()
        ):
            raise RuntimeError("CUDA is not available")

    def prepare(self):

        size = self.config.size

        generator = torch.Generator(device=self.device)
        generator.manual_seed(self.config.seed)

        def random_tensor(*shape):
            return torch.randn(
                *shape,
                generator=generator,
                device=self.device,
                dtype=torch.float32
            )

        if self.config.name == "matmul":

            self.a = random_tensor(size, size)
            self.b = random_tensor(size, size)

        elif self.config.name == "preprocessing":

            self.data = random_tensor(size, size)

        elif self.config.name == "inference":

            self.inputs = random_tensor(size, 256)
            self.w1 = random_tensor(256, 512) * 0.01
            self.b1 = torch.zeros(
                512, device=self.device
            )

            self.w2 = random_tensor(512, 128) * 0.01
            self.b2 = torch.zeros(
                128, device=self.device
            )

            self.w3 = random_tensor(128, 10) * 0.01
            self.b3 = torch.zeros(
                10, device=self.device
            )

    def matrix_multiplication(self):
        return torch.matmul(self.a, self.b)

    def preprocessing(self):

        mean = self.data.mean(dim=0)
        std = self.data.std(dim=0, unbiased=False)

        normalized = (
            self.data - mean
        ) / (std + 1e-8)

        return torch.clamp(normalized, -3, 3)

    def inference(self):

        x = torch.relu(
            self.inputs @ self.w1 + self.b1
        )

        x = torch.relu(
            x @ self.w2 + self.b2
        )

        return x @ self.w3 + self.b3

    @torch.inference_mode()
    def execute(self):

        if self.config.name == "matmul":
            return self.matrix_multiplication()

        if self.config.name == "preprocessing":
            return self.preprocessing()

        if self.config.name == "inference":
            return self.inference()

        raise ValueError(
            f"Unknown workload: {self.config.name}"
        )

    def synchronize(self):

        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)


if __name__ == "__main__":

    import time

    torch.set_num_threads(1)

    for name in (
        "matmul",
        "preprocessing",
        "inference"
    ):

        config = WorkloadConfig(
            name=name,
            size=1024,
            total_tasks=20,
            device="cpu"
        )

        workload = Workload(config)
        workload.prepare()

        # Warm-up
        for _ in range(5):
            workload.execute()

        workload.synchronize()

        start = time.perf_counter()

        for _ in range(config.total_tasks):
            result = workload.execute()

        workload.synchronize()

        elapsed = time.perf_counter() - start

        print(f"\nWorkload: {name}")
        print(f"Output shape: {tuple(result.shape)}")
        print(f"Tasks: {config.total_tasks}")
        print(f"Runtime: {elapsed:.4f} seconds")
        print(
            f"Throughput: "
            f"{config.total_tasks / elapsed:.2f} tasks/sec"
        )
