
import ray
import socket

from ray.util.scheduling_strategies import (
    NodeAffinitySchedulingStrategy
)

from optiweave.cluster import ClusterManager


CUDA_LIB_PATH = "/home/a/ml-venv/lib/python3.11/site-packages/nvidia"

CUDA_LIBRARIES = [
    "cuda_runtime",
    "cuda_nvrtc",
    "cublas",
    "cufft",
    "curand",
    "cusolver",
    "cusparse",
    "cudnn",
    "nccl"
]

LIBRARY_PATH = ":".join(
    f"{CUDA_LIB_PATH}/{library}/lib"
    for library in CUDA_LIBRARIES
)


@ray.remote(num_cpus=1, num_gpus=1)
def test_cuda():

    import cupy as cp

    kernel = cp.RawKernel(r'''
    extern "C" __global__
    void vector_add(
        const float* a,
        const float* b,
        float* c,
        int n
    ) {
        int i = blockIdx.x * blockDim.x
                + threadIdx.x;

        if (i < n) {
            c[i] = a[i] + b[i];
        }
    }
    ''', "vector_add")

    n = 1_000_000

    a = cp.ones(n, dtype=cp.float32)
    b = cp.full(n, 2, dtype=cp.float32)
    c = cp.empty_like(a)

    threads = 256
    blocks = (n + threads - 1) // threads

    kernel(
        (blocks,),
        (threads,),
        (a, b, c, cp.int32(n))
    )

    cp.cuda.Stream.null.synchronize()

    return {
        "hostname": socket.gethostname(),
        "gpu": cp.cuda.runtime.getDeviceProperties(0)[
            "name"
        ].decode(),
        "cupy": cp.__version__,
        "compute_capability": (
            cp.cuda.Device(0).compute_capability
        ),
        "elements": n,
        "correct": bool(cp.all(c == 3))
    }


def main():

    cluster = ClusterManager()

    try:

        cluster.connect()

        nodes = cluster.get_gpu_nodes()

        if not nodes:
            raise RuntimeError("No GPU nodes found")

        futures = []

        for node in nodes:

            future = test_cuda.options(
                scheduling_strategy=(
                    NodeAffinitySchedulingStrategy(
                        node_id=node.node_id,
                        soft=False
                    )
                ),
                runtime_env={
                    "env_vars": {
                        "LD_LIBRARY_PATH": LIBRARY_PATH
                    }
                }
            ).remote()

            futures.append(future)

        results = ray.get(futures)

        print("\nOptiWeave Distributed CUDA Test")
        print("=" * 65)

        for result in results:

            print(f"Hostname: {result['hostname']}")
            print(f"GPU: {result['gpu']}")
            print(f"CuPy: {result['cupy']}")
            print(
                f"Compute capability: "
                f"{result['compute_capability']}"
            )
            print(f"Elements: {result['elements']}")
            print(
                "Correctness:",
                "PASSED" if result["correct"] else "FAILED"
            )
            print("-" * 65)

        assert all(
            result["correct"] for result in results
        )

        print("Distributed CUDA test: PASSED")

    finally:
        cluster.disconnect()


if __name__ == "__main__":
    main()
