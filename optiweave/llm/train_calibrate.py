
import json
from pathlib import Path

import ray
from ray.util.scheduling_strategies import (
    NodeAffinitySchedulingStrategy
)


@ray.remote(num_gpus=1, num_cpus=2)
def calibrate_gpu(
    dataset_root,
    batch_sizes,
    warmup_steps=5,
    benchmark_steps=20
):
    import gc
    import socket
    import time

    import torch

    from optiweave.llm.model import GPT
    from optiweave.llm.model_config import ModelConfig
    from optiweave.llm.token_dataset import TokenDataset

    device = torch.device("cuda:0")

    torch.manual_seed(42)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

    config = ModelConfig(
        vocab_size=16384,
        block_size=256,
        n_layer=6,
        n_head=8,
        n_embd=256
    )

    results = []

    for batch_size in batch_sizes:
        gc.collect()
        torch.cuda.empty_cache()

        model = None
        optimizer = None
        x = y = loss = logits = None

        result = {
            "host": socket.gethostname(),
            "gpu": torch.cuda.get_device_name(0),
            "batch_size": batch_size,
            "context_length": config.block_size,
            "precision": "fp32"
        }

        try:
            torch.manual_seed(42)

            dataset = TokenDataset(
                root=dataset_root,
                split="train",
                block_size=config.block_size,
                seed=42
            )

            model = GPT(config).to(device)
            model.train()

            optimizer = torch.optim.AdamW(
                model.parameters(),
                lr=3e-4,
                weight_decay=0.1,
                betas=(0.9, 0.95)
            )

            result["parameters"] = model.num_parameters()

            for _ in range(warmup_steps):
                x, y = dataset.get_batch(
                    batch_size,
                    device=device
                )

                optimizer.zero_grad(set_to_none=True)

                logits, loss = model(x, y)
                loss.backward()

                torch.nn.utils.clip_grad_norm_(
                    model.parameters(), 1.0
                )

                optimizer.step()

                del logits, loss, x, y
                logits = loss = x = y = None

            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()

            data_seconds = 0.0
            compute_seconds = 0.0
            losses = []

            start = time.perf_counter()

            for _ in range(benchmark_steps):
                data_start = time.perf_counter()

                x, y = dataset.get_batch(
                    batch_size,
                    device=device
                )

                torch.cuda.synchronize()

                data_seconds += (
                    time.perf_counter() - data_start
                )

                compute_start = time.perf_counter()

                optimizer.zero_grad(set_to_none=True)

                logits, loss = model(x, y)
                loss.backward()

                torch.nn.utils.clip_grad_norm_(
                    model.parameters(), 1.0
                )

                optimizer.step()
                torch.cuda.synchronize()

                compute_seconds += (
                    time.perf_counter() - compute_start
                )

                losses.append(loss.item())

                del logits, loss, x, y
                logits = loss = x = y = None

            elapsed = time.perf_counter() - start

            tokens = (
                benchmark_steps
                * batch_size
                * config.block_size
            )

            result.update({
                "status": "success",
                "steps": benchmark_steps,
                "tokens": tokens,
                "elapsed_seconds": elapsed,
                "tokens_per_second": tokens / elapsed,
                "compute_tokens_per_second": (
                    tokens / compute_seconds
                ),
                "mean_step_ms": (
                    elapsed / benchmark_steps * 1000
                ),
                "mean_data_ms": (
                    data_seconds / benchmark_steps * 1000
                ),
                "mean_compute_ms": (
                    compute_seconds / benchmark_steps * 1000
                ),
                "peak_allocated_mib": (
                    torch.cuda.max_memory_allocated()
                    / 1024**2
                ),
                "peak_reserved_mib": (
                    torch.cuda.max_memory_reserved()
                    / 1024**2
                ),
                "initial_loss": losses[0],
                "final_loss": losses[-1]
            })

        except torch.cuda.OutOfMemoryError:
            result["status"] = "oom"

        finally:
            del model, optimizer, x, y, logits, loss

            gc.collect()
            torch.cuda.empty_cache()

        results.append(result)

        print(json.dumps(result), flush=True)

        if result["status"] == "oom":
            break

    return results


def main():
    ray.init(
        address="auto",
        runtime_env={
            "working_dir": str(
                Path(__file__).resolve().parents[2]
            ),
            "excludes": [
                ".git/",
                "results/",
                "**/__pycache__/",
                "*.bin",
                "*.parquet",
                "*.pt"
            ]
        }
    )

    dataset_root = "/mnt/optiweave-data/tokenized"

    futures = []

    for node in ray.nodes():
        if not node["Alive"]:
            continue

        if node["Resources"].get("GPU", 0) < 1:
            continue

        futures.append(
            calibrate_gpu.options(
                scheduling_strategy=NodeAffinitySchedulingStrategy(
                    node_id=node["NodeID"],
                    soft=False
                )
            ).remote(
                dataset_root,
                [1, 2, 4, 8, 16, 32]
            )
        )

    results = []

    for worker_results in ray.get(futures):
        results.extend(worker_results)

    output = Path(
        "results/llm/train_calibration.json"
    )

    output.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    output.write_text(
        json.dumps(results, indent=2)
    )

    print(f"Results saved to {output}")

    ray.shutdown()


if __name__ == "__main__":
    main()
