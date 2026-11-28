
import argparse
import hashlib
import json
import time
from pathlib import Path

import ray


@ray.remote(num_gpus=1, num_cpus=2)
def train_worker(config):
    import math
    import socket

    import torch

    from optiweave.llm.model import GPT
    from optiweave.llm.model_config import ModelConfig
    from optiweave.llm.batch_sampler import (
        DeterministicBatchSampler
    )

    training = config["training"]
    model_config = ModelConfig(**config["model"])

    seed = training["seed"]
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

    device = torch.device("cuda:0")
    gpu = torch.cuda.get_device_name(0)

    expected_gpu = config["distributed"]["target_gpu"]

    if gpu != expected_gpu:
        raise RuntimeError(
            f"Expected {expected_gpu}, got {gpu}"
        )

    model = GPT(model_config).to(device)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=training["learning_rate"],
        weight_decay=training["weight_decay"],
        betas=(
            training["beta1"],
            training["beta2"]
        )
    )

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

    global_batch = training["global_batch_size"]
    micro_batch = training["micro_batch_size"]
    max_steps = training["max_steps"]
    warmup_steps = training.get("warmup_steps", 10)

    if min(global_batch, micro_batch, max_steps) <= 0:
        raise ValueError("Invalid training configuration")

    if training["precision"] != "fp32":
        raise ValueError("Only FP32 currently supported")

    history = []
    validation_history = []

    total_train_seconds = 0.0
    total_data_seconds = 0.0
    total_compute_seconds = 0.0
    total_validation_seconds = 0.0

    def train_step(step):
        model.train()

        torch.cuda.synchronize()
        start = time.perf_counter()

        x, y = train_sampler.get_batch(
            step=step,
            global_batch_size=global_batch,
            device=device
        )

        torch.cuda.synchronize()

        data_seconds = time.perf_counter() - start
        compute_start = time.perf_counter()

        optimizer.zero_grad(set_to_none=True)

        accumulated_loss = torch.zeros(
            (),
            device=device
        )

        for offset in range(
            0, global_batch, micro_batch
        ):
            end = min(
                offset + micro_batch,
                global_batch
            )

            count = end - offset

            logits, loss = model(
                x[offset:end],
                y[offset:end]
            )

            weight = count / global_batch
            weighted_loss = loss * weight

            weighted_loss.backward()

            accumulated_loss += (
                loss.detach() * weight
            )

            del logits, loss, weighted_loss

        grad_norm = torch.nn.utils.clip_grad_norm_(
            model.parameters(),
            training["grad_clip"]
        )

        optimizer.step()
        torch.cuda.synchronize()

        compute_seconds = (
            time.perf_counter() - compute_start
        )

        loss_value = accumulated_loss.item()

        if not math.isfinite(loss_value):
            raise RuntimeError("Non-finite training loss")

        return {
            "loss": loss_value,
            "gradient_norm": float(grad_norm.item()),
            "data_seconds": data_seconds,
            "compute_seconds": compute_seconds,
            "elapsed_seconds": (
                time.perf_counter() - start
            )
        }

    @torch.no_grad()
    def evaluate():
        model.eval()

        losses = []

        for step in range(training["eval_steps"]):
            x, y = val_sampler.get_batch(
                step=step,
                global_batch_size=global_batch,
                device=device
            )

            batch_loss = 0.0

            for offset in range(
                0, global_batch, micro_batch
            ):
                end = min(
                    offset + micro_batch,
                    global_batch
                )

                logits, loss = model(
                    x[offset:end],
                    y[offset:end]
                )

                batch_loss += (
                    loss.item()
                    * (end - offset)
                    / global_batch
                )

                del logits, loss

            losses.append(batch_loss)

        model.train()

        mean_loss = sum(losses) / len(losses)

        return {
            "validation_loss": mean_loss,
            "perplexity": math.exp(mean_loss)
        }

    print(json.dumps({
        "experiment": config["experiment"],
        "host": socket.gethostname(),
        "gpu": gpu,
        "parameters": model.num_parameters(),
        "global_batch_size": global_batch,
        "micro_batch_size": micro_batch
    }), flush=True)

    # Warmup
    for step in range(warmup_steps):
        metrics = train_step(step)

        print(
            f"Warmup {step + 1}/{warmup_steps}: "
            f"loss={metrics['loss']:.4f}",
            flush=True
        )

    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()

    experiment_start = time.perf_counter()

    # Measured training
    for step in range(1, max_steps + 1):
        metrics = train_step(
            warmup_steps + step - 1
        )

        total_train_seconds += (
            metrics["elapsed_seconds"]
        )

        total_data_seconds += (
            metrics["data_seconds"]
        )

        total_compute_seconds += (
            metrics["compute_seconds"]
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

        if (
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
                time.perf_counter() - validation_start
            )

            val["step"] = step
            validation_history.append(val)

            print(
                f"Validation {step}: "
                f"loss={val['validation_loss']:.4f} | "
                f"perplexity={val['perplexity']:.2f}",
                flush=True
            )

    torch.cuda.synchronize()

    wall_seconds = (
        time.perf_counter() - experiment_start
    )

    total_tokens = (
        max_steps
        * global_batch
        * model_config.block_size
    )

    summary = {
        "experiment": config["experiment"],
        "host": socket.gethostname(),
        "gpu": gpu,
        "parameters": model.num_parameters(),
        "precision": training["precision"],
        "global_batch_size": global_batch,
        "micro_batch_size": micro_batch,
        "warmup_steps": warmup_steps,
        "measured_steps": max_steps,
        "total_tokens": total_tokens,
        "training_seconds": total_train_seconds,
        "data_seconds": total_data_seconds,
        "compute_seconds": total_compute_seconds,
        "validation_seconds": total_validation_seconds,
        "wall_seconds": wall_seconds,
        "tokens_per_second": (
            total_tokens / total_train_seconds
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
        "peak_allocated_mib": (
            torch.cuda.max_memory_allocated()
            / 1024**2
        ),
        "peak_reserved_mib": (
            torch.cuda.max_memory_reserved()
            / 1024**2
        )
    }

    state_dict = {
        name: tensor.detach().cpu()
        for name, tensor in model.state_dict().items()
    }

    return {
        "summary": summary,
        "history": history,
        "validation_history": validation_history,
        "model_state": state_dict
    }


@ray.remote(num_gpus=1)
def identify_gpu():
    import torch

    return torch.cuda.get_device_name(0)


def main():
    import torch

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

    if config["distributed"]["num_workers"] != 1:
        raise ValueError(
            "This training engine currently "
            "supports one worker"
        )

    config_hash = hashlib.sha256(
        json.dumps(
            config,
            sort_keys=True
        ).encode()
    ).hexdigest()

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

    target = config["distributed"]["target_gpu"]

    candidates = []

    for node in ray.nodes():
        if (
            node["Alive"]
            and node["Resources"].get("GPU", 0) >= 1
        ):
            strategy = NodeAffinitySchedulingStrategy(
                node_id=node["NodeID"],
                soft=False
            )

            future = identify_gpu.options(
                scheduling_strategy=strategy
            ).remote()

            candidates.append((strategy, future))

    selected = None

    for strategy, future in candidates:
        name = ray.get(future)

        if name == target:
            selected = strategy

    if selected is None:
        raise RuntimeError(
            f"GPU not available: {target}"
        )

    result = ray.get(
        train_worker.options(
            scheduling_strategy=selected
        ).remote(config)
    )

    experiment = config["experiment"]

    output_dir = (
        Path("results/llm") / experiment
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    state_dict = result.pop("model_state")

    result["summary"]["config_sha256"] = config_hash

    (output_dir / "metrics.json").write_text(
        json.dumps(result, indent=2)
    )

    (output_dir / "config.json").write_text(
        json.dumps(config, indent=2)
    )

    torch.save(
        {
            "model_config": config["model"],
            "model_state_dict": state_dict,
            "summary": result["summary"]
        },
        output_dir / "model.pt"
    )

    print("\nFINAL SUMMARY")

    print(json.dumps(
        result["summary"],
        indent=2
    ))

    print(f"Results saved to {output_dir}")

    ray.shutdown()


if __name__ == "__main__":
    main()
