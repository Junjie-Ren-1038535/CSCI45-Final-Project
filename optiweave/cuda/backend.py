
from pathlib import Path

import cupy as cp


KERNEL_DIRECTORY = (
    Path(__file__).resolve().parent / "kernels"
)

TILE_SIZE = 16


class CUDABackend:

    def __init__(self):

        self.kernels = {}

        self.load_kernels()

    def load_kernels(self):

        for name in (
            "matmul_naive",
            "matmul_tiled",
            "fused_activation"
        ):

            path = KERNEL_DIRECTORY / f"{name}.cu"

            source = path.read_text()

            self.kernels[name] = cp.RawKernel(
                source,
                name,
                backend="nvrtc"
            )

    def matmul(self, A, B, method="tiled", out=None):

        if method not in ("naive", "tiled", "cupy"):
            raise ValueError(f"Unknown method: {method}")

        if A.ndim != 2 or B.ndim != 2:
            raise ValueError("Expected two matrices")

        if A.shape != B.shape:
            raise ValueError("Matrix shapes must match")

        if A.shape[0] != A.shape[1]:
            raise ValueError("Expected square matrices")

        if A.shape[0] == 0:
            raise ValueError("Matrices cannot be empty")

        if A.dtype != cp.float32 or B.dtype != cp.float32:
            raise ValueError("Expected float32 matrices")

        if not A.flags.c_contiguous or not B.flags.c_contiguous:
            raise ValueError("Expected contiguous matrices")

        N = A.shape[0]

        if out is None:
            out = cp.empty((N, N), dtype=cp.float32)

        if (
            out.shape != A.shape
            or out.dtype != cp.float32
            or not out.flags.c_contiguous
        ):
            raise ValueError("Invalid output matrix")

        if method == "cupy":

            cp.matmul(A, B, out=out)

            return out

        block = (TILE_SIZE, TILE_SIZE)

        grid = (
            (N + TILE_SIZE - 1) // TILE_SIZE,
            (N + TILE_SIZE - 1) // TILE_SIZE
        )

        kernel = self.kernels[f"matmul_{method}"]

        kernel(
            grid,
            block,
            (A, B, out, cp.int32(N))
        )

        return out


    def activation(
        self,
        X,
        bias,
        method="fused",
        out=None,
        workspace=None
    ):

        if method not in ("fused", "unfused"):
            raise ValueError(
                f"Unknown method: {method}"
            )

        if X.ndim != 2 or bias.ndim != 1:
            raise ValueError("Invalid input dimensions")

        rows, cols = X.shape

        if rows == 0 or cols == 0:
            raise ValueError("Input cannot be empty")

        if rows * cols > 2**31 - 1:
            raise ValueError("Input is too large")

        if bias.shape[0] != cols:
            raise ValueError("Bias shape mismatch")

        if X.dtype != cp.float32 or bias.dtype != cp.float32:
            raise ValueError("Expected float32 inputs")

        if not X.flags.c_contiguous:
            raise ValueError("Input must be contiguous")

        if not bias.flags.c_contiguous:
            raise ValueError("Bias must be contiguous")

        if out is None:
            out = cp.empty_like(X)

        if (
            out.shape != X.shape
            or out.dtype != cp.float32
            or not out.flags.c_contiguous
        ):
            raise ValueError("Invalid output array")

        if method == "unfused":

            if workspace is None:
                workspace = cp.empty_like(X)

            if (
                workspace.shape != X.shape
                or workspace.dtype != cp.float32
                or not workspace.flags.c_contiguous
            ):
                raise ValueError("Invalid workspace")

            cp.add(X, bias, out=workspace)

            cp.maximum(
                workspace,
                cp.float32(0),
                out=out
            )

            return out

        threads = 256

        blocks = (
            rows * cols + threads - 1
        ) // threads

        self.kernels["fused_activation"](
            (blocks,),
            (threads,),
            (
                X,
                bias,
                out,
                cp.int32(rows),
                cp.int32(cols)
            )
        )

        return out


    @staticmethod
    def synchronize():

        cp.cuda.get_current_stream().synchronize()

    @staticmethod
    def device_name():

        properties = cp.cuda.runtime.getDeviceProperties(0)

        return properties["name"].decode()
