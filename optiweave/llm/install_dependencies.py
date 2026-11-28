
import socket
import subprocess
import sys
import time

import ray

from ray.util.scheduling_strategies import (
    NodeAffinitySchedulingStrategy
)


DEPENDENCIES = {
    "cpu-4": [
        "tokenizers==0.23.3"
    ],
    "cpu-5": [
        "tokenizers==0.23.3"
    ],
    "cpu-6": [
        "pyarrow==26.0.1",
        "tokenizers==0.23.3"
    ],
    "cpu-worker-1": [
        "tokenizers==0.23.3"
    ],
    "cpu-worker-02": [
        "tokenizers==0.23.3"
    ],
    "cpu-worker-3": [
        "tokenizers==0.23.3"
    ],
    "gpu-worker": [
        "tokenizers==0.23.3"
    ]
}


@ray.remote(num_cpus=1)
def install_dependencies():

    hostname = socket.gethostname()

    packages = DEPENDENCIES.get(
        hostname,
        []
    )

    if not packages:
        return {
            "hostname": hostname,
            "status": "SKIPPED",
            "output": "Dependencies already installed"
        }

    start = time.perf_counter()

    command = [
        sys.executable,
        "-m",
        "pip",
        "install",
        "--disable-pip-version-check",
        *packages
    ]

    try:

        result = subprocess.run(
            command,
            capture_output=True,
            text=True,
            timeout=600
        )

        elapsed = time.perf_counter() - start

        return {
            "hostname": hostname,
            "executable": sys.executable,
            "packages": packages,
            "status": (
                "PASS"
                if result.returncode == 0
                else "FAIL"
            ),
            "elapsed_seconds": elapsed,
            "output": result.stdout,
            "errors": result.stderr
        }

    except Exception as error:

        return {
            "hostname": hostname,
            "status": "FAIL",
            "output": str(error)
        }


def main():

    ray.init(address="auto")

    nodes = [
        node for node in ray.nodes()
        if node["Alive"]
    ]

    futures = [
        install_dependencies.options(
            scheduling_strategy=(
                NodeAffinitySchedulingStrategy(
                    node_id=node["NodeID"],
                    soft=False
                )
            )
        ).remote()
        for node in nodes
    ]

    print("\nOptiWeave Dependency Installation")
    print("=" * 70)

    while futures:

        ready, futures = ray.wait(
            futures,
            num_returns=1
        )

        result = ray.get(ready[0])

        print("\nNode:", result["hostname"])
        print("Status:", result["status"])

        if "executable" in result:
            print("Python:", result["executable"])

        if "packages" in result:
            print("Packages:", result["packages"])

        if "elapsed_seconds" in result:
            print(
                "Elapsed:",
                f"{result['elapsed_seconds']:.2f}s"
            )

        print(result["output"])

        if result.get("errors"):
            print(result["errors"])

    ray.shutdown()


if __name__ == "__main__":
    main()
