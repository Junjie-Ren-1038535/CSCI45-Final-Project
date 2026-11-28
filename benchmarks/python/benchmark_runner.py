
import gc
import platform
import statistics
import time
from dataclasses import dataclass, asdict

import numpy as np
from threadpoolctl import threadpool_info


@dataclass
class BenchmarkResult:

    language: str
    operation: str
    size: int
    dtype: str
    threads: int
    warmup_iterations: int
    iterations: int
    first_call_ms: float
    mean_ms: float
    median_ms: float
    min_ms: float
    max_ms: float
    std_ms: float
    checksum: float
    samples_ms: list

    def to_dict(self):
        return asdict(self)


class BenchmarkRunner:

    def __init__(self, warmup=5, iterations=20):

        if warmup < 0 or iterations < 2:
            raise ValueError("Invalid iteration counts")

        self.warmup = warmup
        self.iterations = iterations

    def run(
        self,
        operation,
        function,
        size,
        dtype,
        threads,
    ):

        start = time.perf_counter_ns()

        output = function()

        first_call_ms = (
            time.perf_counter_ns() - start
        ) / 1e6

        for _ in range(self.warmup):
            output = function()

        samples = []

        gc.collect()

        for _ in range(self.iterations):

            start = time.perf_counter_ns()

            output = function()

            elapsed = (
                time.perf_counter_ns() - start
            ) / 1e6

            samples.append(elapsed)

        checksum = float(
            np.sum(output, dtype=np.float64)
        )

        if not np.isfinite(checksum):
            raise RuntimeError(
                f"Non-finite result: {operation}"
            )

        return BenchmarkResult(
            language="python",
            operation=operation,
            size=size,
            dtype=dtype,
            threads=threads,
            warmup_iterations=self.warmup,
            iterations=self.iterations,
            first_call_ms=first_call_ms,
            mean_ms=statistics.mean(samples),
            median_ms=statistics.median(samples),
            min_ms=min(samples),
            max_ms=max(samples),
            std_ms=statistics.stdev(samples),
            checksum=checksum,
            samples_ms=samples,
        )

    @staticmethod
    def environment():

        return {
            "hostname": platform.node(),
            "platform": platform.platform(),
            "python_version": platform.python_version(),
            "numpy_version": np.__version__,
            "thread_pools": threadpool_info(),
        }
