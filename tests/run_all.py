
import argparse
import subprocess
import sys
import time


UNIT_TESTS = [
    "tests.test_lr_schedule",
    "tests.test_training_state",
    "tests.sft.test_loss",
]

DATASET_TESTS = [
    "tests.sft.test_dataset",
    "tests.sft.test_sampler",
]

CLUSTER_TESTS = [
    "tests.test_checkpoint_coordinator",
    "tests.test_benchmark",
]

GPU_TESTS = [
    "tests.test_cuda_distributed",
    "tests.test_cuda_inference",
    "tests.test_profiler",
    "tests.test_cuda_engine",
]

BENCHMARK_TESTS = [
    "tests.benchmarks.test_cross_language",
]


def main():
    parser = argparse.ArgumentParser(
        description="OptiWeave standalone test runner"
    )

    parser.add_argument(
        "--suite",
        choices=[
            "unit",
            "dataset",
            "cluster",
            "gpu",
            "benchmark",
            "all",
        ],
        default="unit",
    )

    args = parser.parse_args()

    suites = {
        "unit": UNIT_TESTS,
        "dataset": DATASET_TESTS,
        "cluster": CLUSTER_TESTS,
        "gpu": GPU_TESTS,
        "benchmark": BENCHMARK_TESTS,
        "all": (
            UNIT_TESTS
            + DATASET_TESTS
            + CLUSTER_TESTS
            + GPU_TESTS
            + BENCHMARK_TESTS
        ),
    }

    modules = suites[args.suite]
    results = []

    start = time.perf_counter()

    for module in modules:
        print("\n" + "=" * 72, flush=True)
        print(f"RUNNING: {module}", flush=True)
        print("=" * 72, flush=True)

        test_start = time.perf_counter()

        process = subprocess.run(
            [sys.executable, "-u", "-m", module],
            check=False,
        )

        elapsed = time.perf_counter() - test_start

        results.append({
            "module": module,
            "passed": process.returncode == 0,
            "seconds": elapsed,
            "returncode": process.returncode,
        })

    print("\n" + "=" * 72)
    print("OPTIWEAVE TEST SUMMARY")
    print("=" * 72)

    for result in results:
        status = "PASS" if result["passed"] else "FAIL"

        print(
            f"{status:6s} "
            f"{result['module']:45s} "
            f"{result['seconds']:8.2f}s"
        )

    passed = sum(r["passed"] for r in results)
    failed = len(results) - passed

    print(f"\nTotal:  {len(results)}")
    print(f"Passed: {passed}")
    print(f"Failed: {failed}")
    print(f"Time:   {time.perf_counter() - start:.2f}s")

    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
