
import argparse
import json
from pathlib import Path

import numpy as np
from threadpoolctl import (
    threadpool_limits,
    threadpool_info,
)

from benchmarks.python.benchmark_runner import (
    BenchmarkRunner,
)

from benchmarks.python.operations import (
    create_inputs,
    build_operations,
)


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--sizes",
        nargs="+",
        type=int,
        default=[256, 512, 1024, 2048],
    )

    parser.add_argument(
        "--threads",
        nargs="+",
        type=int,
        default=[1, 2, 4, 8],
    )

    parser.add_argument(
        "--dtypes",
        nargs="+",
        choices=["float32", "float64"],
        default=["float32", "float64"],
    )

    parser.add_argument(
        "--warmup",
        type=int,
        default=5,
    )

    parser.add_argument(
        "--iterations",
        type=int,
        default=20,
    )

    parser.add_argument(
        "--output",
        default="results/cross_language/python.json",
    )

    args = parser.parse_args()

    runner = BenchmarkRunner(
        warmup=args.warmup,
        iterations=args.iterations,
    )

    
    results = []

    for threads in args.threads:

        with threadpool_limits(
            limits=threads,
            user_api="blas",
        ):

            pools = [
                pool for pool in threadpool_info()
                if pool["user_api"] == "blas"
            ]

            if not pools:
                raise RuntimeError(
                    "No BLAS thread pool detected"
                )

            for pool in pools:
                if pool["num_threads"] != threads:
                    raise RuntimeError(
                        f"Requested {threads} BLAS threads, "
                        f"detected {pool['num_threads']}"
                    )

            print(
                f"Verified BLAS threads: {threads}",
                flush=True,
            )

            for dtype_name in args.dtypes:

                dtype = np.dtype(dtype_name)

                for size in args.sizes:

                    a, b, bias = create_inputs(
                        size,
                        dtype,
                    )

                    operations = build_operations(
                        a, b, bias
                    )

                    for name, function in operations.items():

                        result = runner.run(
                            operation=name,
                            function=function,
                            size=size,
                            dtype=dtype_name,
                            threads=threads,
                        )

                        results.append(
                            result.to_dict()
                        )

                        print(
                            f"{name:10s} | "
                            f"size={size:4d} | "
                            f"{dtype_name:7s} | "
                            f"threads={threads} | "
                            f"median={result.median_ms:.4f} ms",
                            flush=True,
                        )


    report = {
        "environment": runner.environment(),
        "configuration": vars(args),
        "results": results,
    }

    output = Path(args.output)

    output.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    output.write_text(
        json.dumps(
            report,
            indent=2,
            allow_nan=False,
        ) + "\n"
    )

    print(f"\nResults saved: {output}")


if __name__ == "__main__":
    main()
