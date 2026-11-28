
import importlib
import socket
import sys
import shutil

import ray

from ray.util.scheduling_strategies import (
    NodeAffinitySchedulingStrategy
)


@ray.remote(num_cpus=1)
def check_worker():

    packages = [
        "ray",
        "numpy",
        "pyarrow",
        "tokenizers"
    ]

    versions = {}

    for package in packages:

        try:
            module = importlib.import_module(package)

            versions[package] = getattr(
                module,
                "__version__",
                "installed"
            )

        except Exception as error:
            versions[package] = (
                f"ERROR: {type(error).__name__}: {error}"
            )

    disk = shutil.disk_usage("/home/a")

    return {
        "hostname": socket.gethostname(),
        "python": sys.version.split()[0],
        "executable": sys.executable,
        "packages": versions,
        "free_disk_gib": disk.free / 1024**3
    }


def main():

    ray.init(address="auto")

    nodes = [
        node for node in ray.nodes()
        if node["Alive"]
    ]

    futures = []

    for node in nodes:

        future = check_worker.options(
            scheduling_strategy=(
                NodeAffinitySchedulingStrategy(
                    node_id=node["NodeID"],
                    soft=False
                )
            )
        ).remote()

        futures.append(future)

    results = ray.get(futures)

    print("\nOptiWeave LLM Worker Environment")
    print("=" * 75)

    for result in sorted(
        results,
        key=lambda item: item["hostname"]
    ):

        print("\nNode:", result["hostname"])
        print("Python:", result["python"])
        print("Executable:", result["executable"])

        print(
            "Free disk:",
            f"{result['free_disk_gib']:.2f} GiB"
        )

        for package, version in result["packages"].items():
            print(f"  {package}: {version}")

    print("\nTotal checked nodes:", len(results))

    ray.shutdown()


if __name__ == "__main__":
    main()
