
import cupy as cp

from optiweave.cuda.backend import CUDABackend


class CUDAInferenceModel:

    def __init__(
        self,
        batch_size=1024,
        method="fused",
        seed=42
    ):

        if batch_size <= 0:
            raise ValueError(
                "Batch size must be positive"
            )

        if method not in ("fused", "unfused"):
            raise ValueError(
                "Invalid activation method"
            )

        self.batch_size = batch_size
        self.method = method
        self.seed = seed

        self.backend = CUDABackend()

        self.input_features = 256
        self.hidden1_features = 512
        self.hidden2_features = 128
        self.output_features = 10

    def prepare(self):

        rng = cp.random.RandomState(self.seed)

        # Input batch
        self.X = rng.standard_normal(
            (
                self.batch_size,
                self.input_features
            ),
            dtype=cp.float32
        )

        # First hidden layer
        self.W1 = rng.standard_normal(
            (
                self.input_features,
                self.hidden1_features
            ),
            dtype=cp.float32
        ) * cp.float32(0.01)

        self.b1 = rng.standard_normal(
            self.hidden1_features,
            dtype=cp.float32
        ) * cp.float32(0.01)

        # Second hidden layer
        self.W2 = rng.standard_normal(
            (
                self.hidden1_features,
                self.hidden2_features
            ),
            dtype=cp.float32
        ) * cp.float32(0.01)

        self.b2 = rng.standard_normal(
            self.hidden2_features,
            dtype=cp.float32
        ) * cp.float32(0.01)

        # Output layer
        self.W3 = rng.standard_normal(
            (
                self.hidden2_features,
                self.output_features
            ),
            dtype=cp.float32
        ) * cp.float32(0.01)

        self.b3 = rng.standard_normal(
            self.output_features,
            dtype=cp.float32
        ) * cp.float32(0.01)

        # Preallocated matrix multiplication outputs
        self.Z1 = cp.empty(
            (
                self.batch_size,
                self.hidden1_features
            ),
            dtype=cp.float32
        )

        self.Z2 = cp.empty(
            (
                self.batch_size,
                self.hidden2_features
            ),
            dtype=cp.float32
        )

        # Preallocated activation outputs
        self.H1 = cp.empty_like(self.Z1)
        self.H2 = cp.empty_like(self.Z2)

        # Final model output
        self.Y = cp.empty(
            (
                self.batch_size,
                self.output_features
            ),
            dtype=cp.float32
        )

        # Additional workspace is only needed
        # for the unfused implementation.
        self.workspace1 = None
        self.workspace2 = None

        if self.method == "unfused":

            self.workspace1 = cp.empty_like(
                self.Z1
            )

            self.workspace2 = cp.empty_like(
                self.Z2
            )

        self.synchronize()

    def forward(self):

        # Layer 1
        cp.matmul(
            self.X,
            self.W1,
            out=self.Z1
        )

        self.backend.activation(
            self.Z1,
            self.b1,
            method=self.method,
            out=self.H1,
            workspace=self.workspace1
        )

        # Layer 2
        cp.matmul(
            self.H1,
            self.W2,
            out=self.Z2
        )

        self.backend.activation(
            self.Z2,
            self.b2,
            method=self.method,
            out=self.H2,
            workspace=self.workspace2
        )

        # Output layer
        cp.matmul(
            self.H2,
            self.W3,
            out=self.Y
        )

        cp.add(
            self.Y,
            self.b3,
            out=self.Y
        )

        return self.Y

    def reference_forward(self):

        h1 = cp.maximum(
            self.X @ self.W1 + self.b1,
            cp.float32(0)
        )

        h2 = cp.maximum(
            h1 @ self.W2 + self.b2,
            cp.float32(0)
        )

        return h2 @ self.W3 + self.b3

    def execute(self):

        return self.forward()

    def synchronize(self):

        self.backend.synchronize()

    @property
    def parameter_count(self):

        return sum(
            array.size
            for array in (
                self.W1,
                self.b1,
                self.W2,
                self.b2,
                self.W3,
                self.b3
            )
        )

    @property
    def workspace_bytes(self):

        return sum(
            array.nbytes
            for array in (
                self.workspace1,
                self.workspace2
            )
            if array is not None
        )
