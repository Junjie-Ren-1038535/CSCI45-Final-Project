
import argparse
import hashlib
import json
import uuid
from pathlib import Path

import ray

from ray.train import ScalingConfig
from ray.train.torch import TorchTrainer, TorchConfig


def train_worker(config):
    import math
    import socket
    import time

    from contextlib import nullcontext

    import torch
    import torch.distributed as dist

    from torch.nn.parallel import (
        DistributedDataParallel as DDP
    )

    from torch.distributed.algorithms.ddp_comm_hooks import (
        default_hooks
    )

    from ray.train.torch import get_device

    from optiweave.llm.model import GPT
    from optiweave.llm.model_config import ModelConfig
    from optiweave.llm.batch_sampler import (
        DeterministicBatchSampler
    )

    training = config["training"]
    distributed = config["distributed"]

    rank = dist.get_rank()
    world_size = dist.get_world_size()

    device = get_device()
    gpu = torch.cuda.get_device_name(device)

    torch.cuda.set_device(device)

    seed = training["seed"]

    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

    model_config = ModelConfig(**config["model"])

    raw_model = GPT(model_config).to(device)

    model = DDP(
        raw_model,
        device_ids=[device.index],
        broadcast_buffers=False,
        gradient_as_bucket_view=True,
        bucket_cap_mb=25
    )

    communication = distributed[
        "communication_precision"
    ]

    if communication == "fp16":
        model.register_comm_hook(
            state=None,
            hook=default_hooks.fp16_compress_hook
        )
    elif communication != "fp32":
        raise ValueError("Unsupported communication dtype")

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=training["learning_rate"],
        weight_decay=training["weight_decay"],
        betas=(
            training["beta1"],
            training["beta2"]
        )
    )

    allocations = distributed["allocations"]

    global_batch = training["global_batch_size"]

    local_batch = allocations[gpu]["batch_size"]

    micro_batch = allocations[gpu][
        "micro_batch_size"
    ]

    # Use a consistent global sample ordering,
    # independent of Ray's rank assignment.
    gpu_order = list(allocations)

    start_index = sum(
        allocations[name]["batch_size"]
        for name in gpu_order[:gpu_order.index(gpu)]
    )

    assert sum(
        item["batch_size"]
        for item in allocations.values()
    ) == global_batch

    assert local_batch > 0
    assert micro_batch > 0

    worker_info = {
        "rank": rank,
        "host": socket.gethostname(),
        "gpu": gpu,
        "local_batch": local_batch,
        "micro_batch": micro_batch,
        "start_index": start_index,
        "loss_weight": (
            world_size * local_batch / global_batch
        )
    }

    workers = [None] * world_size

    dist.all_gather_object(
        workers,
        worker_info
    )

    if rank == 0:
        print(json.dumps(workers, indent=2), flush=True)

    train_sampler = DeterministicBatchSampler(
        root=config["dataset_root"],
        split="train",
        block_size=model_config.block_size,
        seed=seed
    )

    val_sampler = DeterministicBatchSampler(
        root=config["dataset_root"],
        split="validation",
        block_size=model_config.block_size,
        seed=seed + 10000
    )

    max_steps = training["max_steps"]
    warmup_steps = training.get("warmup_steps", 10)

    history = []
    validation_history = []

    total_train_seconds = 0.0
    total_validation_seconds = 0.0

    def train_step(step):
        model.train()

        torch.cuda.synchronize()

        start = time.perf_counter()

        x, y = train_sampler.get_batch(
            step=step,
            global_batch_size=global_batch,
            start=start_index,
            count=local_batch,
            device=device
        )

        torch.cuda.synchronize()

        data_seconds = time.perf_counter() - start

        optimizer.zero_grad(set_to_none=True)

        local_loss = torch.zeros(
            (),
            device=device
        )

        for offset in range(
            0, local_batch, micro_batch
        ):
            end = min(
                offset + micro_batch,
                local_batch
            )

            count = end - offset

            is_last = end == local_batch

            sync_context = (
                nullcontext()
                if is_last
                else model.no_sync()
            )

            with sync_context:
                logits, loss = model(
                    x[offset:end],
                    y[offset:end]
                )

                # DDP averages across workers.
                # Correct for unequal batch sizes.
                weight = (
                    world_size * count / global_batch
                )

                weighted_loss = loss * weight

                weighted_loss.backward()

                local_loss += (
                    loss.detach()
                    * count
                    / global_batch
                )

                del logits, loss, weighted_loss

        grad_norm = torch.nn.utils.clip_grad_norm_(
            model.parameters(),
            training["grad_clip"],
            error_if_nonfinite=True
        )

        optimizer.step()

        torch.cuda.synchronize()

        local_elapsed = (
            time.perf_counter() - start
        )

        # Sum the sample-weighted loss.
        dist.all_reduce(
            local_loss,
            op=dist.ReduceOp.SUM
        )

        timing = torch.tensor(
            [local_elapsed, data_seconds],
            dtype=torch.float64,
            device=device
        )

        dist.all_reduce(
            timing,
            op=dist.ReduceOp.MAX
        )

        torch.cuda.synchronize()

        loss_value = local_loss.item()

        if not math.isfinite(loss_value):
            raise RuntimeError("Non-finite loss")

        return {
            "loss": loss_value,
            "gradient_norm": grad_norm.item(),
            "slowest_worker_seconds": timing[0].item(),
            "max_data_seconds": timing[1].item(),
            "elapsed_seconds": (
                time.perf_counter() - start
            )
        }

    @torch.no_grad()
    def evaluate():
        raw_model.eval()

        # Distributed validation with the same
        # global samples as the standalone baseline.
        local_sum = torch.zeros(
            (),
            device=device,
            dtype=torch.float64
        )

        for step in range(training["eval_steps"]):
            x, y = val_sampler.get_batch(
                step=step,
                global_batch_size=global_batch,
                start=start_index,
                count=local_batch,
                device=device
            )

            for offset in range(
                0, local_batch, micro_batch
            ):
                end = min(
                    offset + micro_batch,
                    local_batch
                )

                logits, loss = raw_model(
                    x[offset:end],
                    y[offset:end]
                )

                local_sum += (
                    loss.detach().double()
                    * (end - offset)
                    / global_batch
                )

                del logits, loss

        dist.all_reduce(
            local_sum,
            op=dist.ReduceOp.SUM
        )

        mean_loss = (
            local_sum.item()
            / training["eval_steps"]
        )

        raw_model.train()

        return {
            "validation_loss": mean_loss,
            "perplexity": math.exp(mean_loss)
        }

    # Warmup
    for step in range(warmup_steps):
        metrics = train_step(step)

        if rank == 0:
            print(
                f"Warmup {step + 1}/{warmup_steps}: "
                f"loss={metrics['loss']:.4f}",
                flush=True
            )

    dist.barrier()
    torch.cuda.synchronize()

    torch.cuda.reset_peak_memory_stats()

    experiment_start = time.perf_counter()

    for step in range(1, max_steps + 1):
        metrics = train_step(
            warmup_steps + step - 1
        )

        total_train_seconds += (
            metrics["elapsed_seconds"]
        )

        tokens = (
            global_batch * model_config.block_size
        )

        metrics.update({
            "step": step,
            "tokens": tokens,
            "tokens_per_second": (
                tokens / metrics["elapsed_seconds"]
            )
        })

        history.append(metrics)

        if rank == 0 and (
            step == 1
            or step % training["log_interval"] == 0
        ):
            print(
                f"Step {step}/{max_steps} | "
                f"loss={metrics['loss']:.4f} | "
                f"tokens/s="
                f"{metrics['tokens_per_second']:.1f}",
                flush=True
            )

        if (
            step % training["eval_interval"] == 0
            or step == max_steps
        ):
            validation_start = time.perf_counter()

            val = evaluate()

            total_validation_seconds += (
                time.perf_counter()
                - validation_start
            )

            val["step"] = step
            validation_history.append(val)

            if rank == 0:
                print(
                    f"Validation {step}: "
                    f"loss={val['validation_loss']:.4f} | "
                    f"perplexity={val['perplexity']:.2f}",
                    flush=True
                )

    dist.barrier()
    torch.cuda.synchronize()

    wall_seconds = (
        time.perf_counter() - experiment_start
    )

    worker_metrics = {
        **worker_info,
        "training_seconds": total_train_seconds,
        "validation_seconds": total_validation_seconds,
        "wall_seconds": wall_seconds,
        "peak_allocated_mib": (
            torch.cuda.max_memory_allocated()
            / 1024**2
        ),
        "peak_reserved_mib": (
            torch.cuda.max_memory_reserved()
            / 1024**2
        )
    }

    all_worker_metrics = [None] * world_size

    dist.all_gather_object(
        all_worker_metrics,
        worker_metrics
    )

    total_tokens = (
        max_steps
        * global_batch
        * model_config.block_size
    )

    training_seconds = max(
        item["training_seconds"]
        for item in all_worker_metrics
    )

    wall_seconds = max(
        item["wall_seconds"]
        for item in all_worker_metrics
    )

    if rank == 0:
        summary = {
            "experiment": config["experiment"],
            "strategy": distributed["strategy"],
            "communication_precision": communication,
            "parameters": raw_model.num_parameters(),
            "precision": training["precision"],
            "world_size": world_size,
            "global_batch_size": global_batch,
            "warmup_steps": warmup_steps,
            "measured_steps": max_steps,
            "total_tokens": total_tokens,
            "training_seconds": training_seconds,
            "wall_seconds": wall_seconds,
            "tokens_per_second": (
                total_tokens / training_seconds
            ),
            "end_to_end_tokens_per_second": (
                total_tokens / wall_seconds
            ),
            "initial_loss": history[0]["loss"],
            "final_loss": history[-1]["loss"],
            "final_validation_loss": (
                validation_history[-1]["validation_loss"]
            ),
            "final_perplexity": (
                validation_history[-1]["perplexity"]
            ),
            "workers": all_worker_metrics
        }

        output = Path(config["temporary_output"])

        output.mkdir(
            parents=True,
            exist_ok=True
        )

        (output / "metrics.json").write_text(
            json.dumps({
                "summary": summary,
                "history": history,
                "validation_history": validation_history
            }, indent=2)
        )

        torch.save(
            {
                "model_config": config["model"],
                "model_state_dict": {
                    name: tensor.detach().cpu()
                    for name, tensor
                    in raw_model.state_dict().items()
                },
                "summary": summary
            },
            output / "model.pt"
        )

        print(
            json.dumps(summary, indent=2),
            flush=True
        )

    dist.barrier()


@ray.remote(num_cpus=1)
def collect_results(path):
    directory = Path(path)

    if not (directory / "metrics.json").exists():
        return None

    return {
        "metrics": (
            directory / "metrics.json"
        ).read_text(),
        "model": (
            directory / "model.pt"
        ).read_bytes()
    }


def main():
    from ray.util.scheduling_strategies import (
        NodeAffinitySchedulingStrategy
    )

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--config",
        required=True
    )

    parser.add_argument(
        "--steps",
        type=int,
        default=None
    )

    args = parser.parse_args()

    config = json.loads(
        Path(args.config).read_text()
    )

    if args.steps is not None:
        config["training"]["max_steps"] = args.steps
        config["experiment"] += f"_steps{args.steps}"

    config_hash = hashlib.sha256(
        json.dumps(
            config,
            sort_keys=True
        ).encode()
    ).hexdigest()

    temporary_output = (
        f"/tmp/optiweave-training-{uuid.uuid4().hex}"
    )

    config["temporary_output"] = temporary_output

    ray.init(
        address="auto",
        runtime_env={
            "working_dir": str(
                Path(__file__).resolve().parents[2]
            ),
            "excludes": [
                ".git/",
                "results/",
                "checkpoints/",
                "**/__pycache__/",
                "*.bin",
                "*.parquet",
                "*.pt"
            ]
        }
    )

    trainer = TorchTrainer(
        train_loop_per_worker=train_worker,
        train_loop_config=config,
        scaling_config=ScalingConfig(
            num_workers=2,
            use_gpu=True,
            resources_per_worker={"CPU": 2}
        ),
        torch_config=TorchConfig(
            backend="nccl",
            timeout_s=300
        )
    )

    trainer.fit()

    futures = []

    for node in ray.nodes():
        if (
            node["Alive"]
            and node["Resources"].get("GPU", 0)
        ):
            futures.append(
                collect_results.options(
                    scheduling_strategy=(
                        NodeAffinitySchedulingStrategy(
                            node_id=node["NodeID"],
                            soft=False
                        )
                    )
                ).remote(temporary_output)
            )

    results = [
        result
        for result in ray.get(futures)
        if result is not None
    ]

    if len(results) != 1:
        raise RuntimeError(
            "Expected one rank-zero result"
        )

    result = results[0]

    metrics = json.loads(result["metrics"])

    metrics["summary"]["config_sha256"] = config_hash

    output = (
        Path("results/llm")
        / config["experiment"]
    )

    output.mkdir(
        parents=True,
        exist_ok=True
    )

    config.pop("temporary_output")

    (output / "config.json").write_text(
        json.dumps(config, indent=2)
    )

    (output / "metrics.json").write_text(
        json.dumps(metrics, indent=2)
    )

    (output / "model.pt").write_bytes(
        result["model"]
    )

    print("\nFINAL SUMMARY")

    print(json.dumps(
        metrics["summary"],
        indent=2
    ))

    print(f"Results saved to {output}")

    ray.shutdown()


if __name__ == "__main__":
    main()
