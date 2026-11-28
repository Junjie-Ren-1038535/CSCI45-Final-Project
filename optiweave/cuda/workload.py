
import cupy as cp

from optiweave.cuda.backend import CUDABackend
from optiweave.cuda.inference import CUDAInferenceModel
from optiweave.workload import WorkloadConfig


class CUDAWorkload:

    def __init__(self, config: WorkloadConfig):

        self.config = config
        self.backend = CUDABackend()
        self.model = None

        self.method = config.kernel

        if self.method == "default":

            if config.name == "matmul":
                self.method = "cupy"

            elif config.name in (
                "activation", "inference"
            ):
                self.method = "fused"

    def prepare(self):

        rng = cp.random.RandomState(
            self.config.seed
        )

        size = self.config.size

        if self.config.name == "matmul":

            self.A = rng.random_sample(
                (size, size),
                dtype=cp.float32
            )

            self.B = rng.random_sample(
                (size, size),
                dtype=cp.float32
            )

            self.output = cp.empty_like(self.A)

        elif self.config.name == "activation":

            self.X = rng.standard_normal(
                (size, size),
                dtype=cp.float32
            )

            self.bias = rng.standard_normal(
                size,
                dtype=cp.float32
            )

            self.output = cp.empty_like(self.X)

            self.workspace = None

            if self.method == "unfused":

                self.workspace = cp.empty_like(
                    self.X
                )

        elif self.config.name == "inference":

            self.model = CUDAInferenceModel(
                batch_size=size,
                method=self.method,
                seed=self.config.seed
            )

            self.model.prepare()

        else:

            raise ValueError(
                "Unsupported CUDA workload"
            )

        self.synchronize()

    def execute(self):

        if self.config.name == "matmul":

            return self.backend.matmul(
                self.A,
                self.B,
                method=self.method,
                out=self.output
            )

        if self.config.name == "activation":

            return self.backend.activation(
                self.X,
                self.bias,
                method=self.method,
                out=self.output,
                workspace=self.workspace
            )

        if self.config.name == "inference":

            return self.model.forward()

        raise ValueError("Unsupported workload")

    def synchronize(self):

        self.backend.synchronize()
