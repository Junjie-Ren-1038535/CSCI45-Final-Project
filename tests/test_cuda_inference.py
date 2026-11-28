
import socket

import ray

from ray.util.scheduling_strategies import (
    NodeAffinitySchedulingStrategy
)

from optiweave.cluster import ClusterManager
from optiweave.cuda.benchmark import LIBRARY_PATH


@ray.remote(num_cpus=1, num_gpus=1)
def validate_inference(batch_sizes):

    import cupy as cp

    from optiweave.cuda.inference import (
        CUDAInferenceModel
    )

    results = []

    for batch_size in batch_sizes:

        unfused = CUDAInferenceModel(
            batch_size=batch_size,
            method="unfused",
            seed=42
        )

        fused = CUDAInferenceModel(
            batch_size=batch_size,
            method="fused",
            seed=42
        )

        unfused.prepare()
        fused.prepare()

        unfused_output = unfused.forward()
        fused_output = fused.forward()

        reference = unfused.reference_forward()

        fused.synchronize()

        unfused_correct = bool(
            cp.allclose(
                unfused_output,
                reference,
                rtol=1e-5,
                atol=1e-6
            )
        )

        fused_correct = bool(
            cp.allclose(
                fused_output,
                reference,
                rtol=1e-5,
                atol=1e-6
            )
        )

        equivalent = bool(
            cp.allclose(
                unfused_output,
                fused_output,
                rtol=1e-5,
                atol=1e-6
            )
        )

        max_error = float(
            cp.max(
                cp.abs(
                    unfused_output - fused_output
                )
            )
        )

        correct = (
            unfused_correct
            and fused_correct
            and equivalent
        )

        if not correct:

            raise RuntimeError(
                f"Inference validation failed: "
                f"{socket.gethostname()}, "
                f"batch={batch_size}"
            )

        results.append({
            "hostname": socket.gethostname(),
            "gpu": fused.backend.device_name(),
            "batch_size": batch_size,
            "output_shape": fused_output.shape,
            "parameters": fused.parameter_count,
            "max_error": max_error,
            "workspace_saved_mib": (
                unfused.workspace_bytes
                - fused.workspace_bytes
            ) / (1024 ** 2),
            "correct": correct
        })

    return results


def main():

    cluster = ClusterManager()

    try:

        cluster.connect()

        nodes = cluster.get_gpu_nodes()

        if not nodes:
            raise RuntimeError(
                "No GPU nodes available"
            )

        batch_sizes = [
            128,
            257,
            1024,
            4096,
            8192
        ]

        futures = []

        for node in nodes:

            future = validate_inference.options(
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
            ).remote(batch_sizes)

            futures.append(future)

        worker_results = ray.get(futures)

        print("\nOptiWeave CUDA Inference Validation")
        print("=" * 110)

        print(
            f"{'GPU':<26}"
            f"{'Batch':>10}"
            f"{'Parameters':>14}"
            f"{'Max Error':>16}"
            f"{'Saved MiB':>14}"
            f"{'Correct':>12}"
        )

        print("-" * 110)

        for results in worker_results:

            for result in results:

                print(
                    f"{result['gpu']:<26}"
                    f"{result['batch_size']:>10}"
                    f"{result['parameters']:>14}"
                    f"{result['max_error']:>16.8f}"
                    f"{result['workspace_saved_mib']:>14.2f}"
                    f"{'PASS':>12}"
                )

        print("=" * 110)

    finally:

        cluster.disconnect()


if __name__ == "__main__":
    main()
