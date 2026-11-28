
import argparse
import json
from pathlib import Path


class AdaptiveScheduler:

    def __init__(self, calibration_path):
        self.calibration = json.loads(
            Path(calibration_path).read_text()
        )

        self.profiles = {}

        for row in self.calibration:
            if row["status"] != "success":
                continue

            gpu = row["gpu"]
            batch = row["batch_size"]

            self.profiles.setdefault(gpu, {})[batch] = {
                "step_ms": row["mean_step_ms"],
                "tokens_per_second": row["tokens_per_second"],
                "memory_mib": row["peak_reserved_mib"]
            }

    def estimate_time(
        self,
        gpu,
        local_batch,
        micro_batch
    ):
        profile = self.profiles[gpu]

        full_batches, remainder = divmod(
            local_batch,
            micro_batch
        )

        elapsed = (
            full_batches
            * profile[micro_batch]["step_ms"]
        )

        if remainder:
            if remainder in profile:
                elapsed += profile[remainder]["step_ms"]
            else:
                larger = min(
                    size for size in profile
                    if size >= remainder
                )

                elapsed += profile[larger]["step_ms"]

        return elapsed / 1000

    def optimize(
        self,
        global_batch,
        communication_ms=173.71,
        top_k=5
    ):
        rtx = "NVIDIA GeForce RTX 3060"
        gtx = "NVIDIA GeForce GTX 1050"

        candidates = []

        for rtx_micro in [8, 16, 32]:
            for gtx_micro in [4, 8, 16]:

                for rtx_batch in range(
                    1, global_batch
                ):
                    gtx_batch = (
                        global_batch - rtx_batch
                    )

                    rtx_seconds = self.estimate_time(
                        rtx,
                        rtx_batch,
                        rtx_micro
                    )

                    gtx_seconds = self.estimate_time(
                        gtx,
                        gtx_batch,
                        gtx_micro
                    )

                    step_seconds = (
                        max(rtx_seconds, gtx_seconds)
                        + communication_ms / 1000
                    )

                    candidates.append({
                        "global_batch_size": global_batch,
                        "rtx_batch": rtx_batch,
                        "gtx_batch": gtx_batch,
                        "rtx_micro_batch": rtx_micro,
                        "gtx_micro_batch": gtx_micro,
                        "rtx_seconds": rtx_seconds,
                        "gtx_seconds": gtx_seconds,
                        "estimated_step_seconds": (
                            step_seconds
                        ),
                        "estimated_tokens_per_second": (
                            global_batch * 256
                            / step_seconds
                        )
                    })

        candidates.sort(
            key=lambda row: row[
                "estimated_tokens_per_second"
            ],
            reverse=True
        )

        return candidates[:top_k]


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--batch",
        type=int,
        default=1024
    )

    parser.add_argument(
        "--top-k",
        type=int,
        default=5
    )

    args = parser.parse_args()

    scheduler = AdaptiveScheduler(
        "results/llm/train_calibration.json"
    )

    results = scheduler.optimize(
        global_batch=args.batch,
        top_k=args.top_k
    )

    print(json.dumps(results, indent=2))

    output = Path(
        f"results/llm/scheduler_batch{args.batch}.json"
    )

    output.write_text(
        json.dumps(results, indent=2)
    )

    print(f"Saved: {output}")


if __name__ == "__main__":
    main()
