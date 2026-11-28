
import csv

from dataclasses import dataclass, asdict
from datetime import datetime, timezone
from pathlib import Path

from optiweave.engine import ExecutionResult


@dataclass
class BenchmarkMetrics:
    timestamp: str
    mode: str
    workload: str
    device: str
    size: int
    total_tasks: int
    completed_tasks: int
    workers: int
    runtime_seconds: float
    throughput: float
    speedup: float
    runtime_reduction_percent: float
    scaling_efficiency_percent: float
    backend: str = "torch"
    kernel: str = "defualt"


class PerformanceMetrics:

    def __init__(self):
        self.results: list[ExecutionResult] = []
        self.timestamp = datetime.now(
            timezone.utc
        ).isoformat()

    def add_result(self, result: ExecutionResult):

        if self.results:
            reference = self.results[0]

            for field in (
                "workload",
                "device",
                "size",
                "total_tasks",
                "backend",
                "kernel"
            ):
                if getattr(result, field) != getattr(
                    reference, field
                ):
                    raise ValueError(
                        f"Incompatible benchmark: {field}"
                    )

        self.results.append(result)

    def get_baseline(self) -> ExecutionResult:

        for result in self.results:
            if result.mode == "single":
                return result

        raise RuntimeError(
            "Single-node baseline is required"
        )

    def calculate(self) -> list[BenchmarkMetrics]:

        baseline = self.get_baseline()
        metrics = []

        for result in self.results:

            speedup = (
                baseline.runtime_seconds
                / result.runtime_seconds
            )

            reduction = (
                1 - result.runtime_seconds
                / baseline.runtime_seconds
            ) * 100

            worker_ratio = (
                len(result.workers)
                / len(baseline.workers)
            )

            efficiency = (
                speedup / worker_ratio
            ) * 100

            metrics.append(
                BenchmarkMetrics(
                    timestamp=self.timestamp,
                    mode=result.mode,
                    workload=result.workload,
                    device=result.device,
                    size=result.size,
                    total_tasks=result.total_tasks,
                    completed_tasks=result.completed_tasks,
                    workers=len(result.workers),
                    runtime_seconds=result.runtime_seconds,
                    throughput=result.throughput,
                    speedup=speedup,
                    runtime_reduction_percent=reduction,
                    scaling_efficiency_percent=efficiency,
                    backend=result.backend,
                    kernel=result.kernel
                )
            )

        return metrics

    def print_comparison(self):

        metrics = self.calculate()

        print("\nOptiWeave Performance Comparison")
        print("=" * 90)

        print(
            f"{'Mode':<16}"
            f"{'Workers':>9}"
            f"{'Time (s)':>12}"
            f"{'Tasks/s':>12}"
            f"{'Speedup':>10}"
            f"{'Reduction':>13}"
            f"{'Efficiency':>13}"
        )

        print("-" * 90)

        for item in metrics:

            print(
                f"{item.mode:<16}"
                f"{item.workers:>9}"
                f"{item.runtime_seconds:>12.4f}"
                f"{item.throughput:>12.2f}"
                f"{item.speedup:>9.2f}x"
                f"{item.runtime_reduction_percent:>12.2f}%"
                f"{item.scaling_efficiency_percent:>12.2f}%"
            )

        print("=" * 90)

        best = min(
            metrics,
            key=lambda item: item.runtime_seconds
        )

        print(f"Best strategy: {best.mode}")
        print(f"Speedup: {best.speedup:.2f}x")

    def save_csv(
        self,
        filename="results/optiweave_benchmarks.csv"
    ):

        rows = [
            asdict(item)
            for item in self.calculate()
        ]

        path = Path(filename)
        path.parent.mkdir(
            parents=True, exist_ok=True
        )
        self.validate_csv_schema(
            path,
            list(rows[0].keys())
        )

        write_header = (
            not path.exists()
            or path.stat().st_size == 0
        )

        with path.open("a", newline="") as file:

            writer = csv.DictWriter(
                file,
                fieldnames=list(rows[0].keys())
            )

            if write_header:
                writer.writeheader()

            writer.writerows(rows)

        print(f"Benchmark results saved to {path}")

    def save_worker_csv(
        self,
        filename="results/optiweave_workers.csv"
    ):

        rows = []

        for result in self.results:

            for worker in result.workers:

                rows.append({
                    "timestamp": self.timestamp,
                    "mode": result.mode,
                    "workload": result.workload,
                    "device": result.device,
                    "size": result.size,
                    "backend": result.backend,
                    "kernel": result.kernel,
                    **asdict(worker)
                })

        if not rows:
            return

        path = Path(filename)
        path.parent.mkdir(
            parents=True, exist_ok=True
        )
        self.validate_csv_schema(
            path,
            list(rows[0].keys())
        )

        write_header = (
            not path.exists()
            or path.stat().st_size == 0
        )

        with path.open("a", newline="") as file:

            writer = csv.DictWriter(
                file,
                fieldnames=list(rows[0].keys())
            )

            if write_header:
                writer.writeheader()

            writer.writerows(rows)

        print(f"Worker results saved to {path}")


    @staticmethod
    def validate_csv_schema(path, fieldnames):

        if not path.exists():
            return

        if path.stat().st_size == 0:
            return

        with path.open("r", newline="") as file:

            reader = csv.reader(file)

            existing_header = next(reader, [])

        if existing_header != list(fieldnames):

            raise ValueError(
                f"Incompatible CSV schema: {path}. "
                "Choose a new output filename."
            )
