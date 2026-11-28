
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from benchmarks.python.operations import (
    create_inputs,
    build_operations,
)


def main():

    root = Path(
        "results/cross_language/validation"
    )

    passed = 0
    failed = 0

    with threadpool_limits(
        limits=1,
        user_api="blas",
    ):

        for dtype_name in ("float32", "float64"):

            dtype = np.dtype(dtype_name)

            if dtype_name == "float32":
                rtol = 1e-4
                atol = 1e-4
            else:
                rtol = 1e-10
                atol = 1e-10

            for size in (32, 128, 256):

                a, b, bias = create_inputs(
                    size, dtype
                )

                operations = build_operations(
                    a, b, bias
                )

                for name, operation in operations.items():

                    expected = np.asarray(
                        operation()
                    ).ravel(order="F")

                    filename = root / (
                        f"{name}_{size}_{dtype_name}.bin"
                    )

                    actual = np.fromfile(
                        filename,
                        dtype=dtype,
                    )

                    if expected.shape != actual.shape:
                        raise AssertionError(
                            f"Shape mismatch: {filename}"
                        )

                    max_error = float(
                        np.max(
                            np.abs(
                                expected.astype(np.float64)
                                - actual.astype(np.float64)
                            )
                        )
                    )

                    matches = np.allclose(
                        expected,
                        actual,
                        rtol=rtol,
                        atol=atol,
                    )

                    if matches:
                        passed += 1
                    else:
                        failed += 1

                    print(
                        f"{name:10s} | "
                        f"size={size:3d} | "
                        f"{dtype_name:7s} | "
                        f"max_error={max_error:.3e} | "
                        f"{'PASS' if matches else 'FAIL'}"
                    )

    print(f"\nPassed: {passed}")
    print(f"Failed: {failed}")

    if failed:
        raise AssertionError(
            "Cross-language validation failed"
        )

    print("PASS: All numerical equivalence tests")


if __name__ == "__main__":
    main()
