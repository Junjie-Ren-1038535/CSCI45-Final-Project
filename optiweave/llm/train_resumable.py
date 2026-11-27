
import argparse
import hashlib
import json
import uuid
from pathlib import Path

import ray

from ray.train import ScalingConfig
from ray.train.torch import TorchTrainer, TorchConfig
from optiweave.llm.checkpoint_coordinator import (
    create_checkpoint_coordinator,
    serialize_checkpoint,
    deserialize_checkpoint,
)

from optiweave.llm.inference_export import (
    build_inference_state,
    serialize_inference,
)

from optiweave.llm.training_state import (
    config_fingerprint,
)

from optiweave.llm.dataset_fingerprint import (
    build_dataset_manifest,
)

from optiweave.llm.distributed_state import (
    collect_distributed_state,
    restore_distributed_state,
)

from optiweave.llm.lr_schedule import (
    cosine_learning_rate,
    set_optimizer_learning_rate,
)





def train_worker(config):
    import math
    import socket
    import time
    import random
    import numpy as np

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
    random.seed(seed)
    np.random.seed(seed)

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
    warmup_steps = training["warmup_steps"]

    continuation_start = config.get(
        "continuation", {}
    ).get("start_step", 0)

    schedule_steps = max_steps - continuation_start

    if not 0 <= continuation_start < max_steps:
        raise ValueError("Invalid continuation start")

    if not 0 <= warmup_steps < schedule_steps - 1:
        raise ValueError("Invalid continuation warmup")


    execution = config["_execution"]

    stop_at_step = execution["stop_at_step"]

    coordinator = execution["coordinator"]

    fingerprints = execution["fingerprints"]

    tokens_per_step = (
        global_batch * model_config.block_size
    )

    # Verify the dataset visible to this worker.
    manifest = build_dataset_manifest(
        dataset_root=config["dataset_root"],
        expected_vocab_size=model_config.vocab_size,
    )

    for key in (
        "dataset_sha256",
        "tokenizer_sha256",
    ):
        if manifest[key] != fingerprints[key]:
            raise RuntimeError(
                f"Worker dataset mismatch: {key}"
            )

    # Verify that the expected GPU allocation
    # is represented exactly once.
    actual_gpus = [
        item["gpu"] for item in workers
    ]

    if (
        len(actual_gpus) != len(allocations)
        or set(actual_gpus) != set(allocations)
    ):
        raise RuntimeError(
            f"Unexpected GPU configuration: {actual_gpus}"
        )

    global_step = 0
    best_validation_loss = float("inf")

    history = []
    validation_history = []

    if execution["resume"]:
        recovered = ray.get(
            coordinator.load_recovery.remote()
        )

        state = deserialize_checkpoint(
            recovered["payload"]
        )

        restored = restore_distributed_state(
            state=state,
            raw_model=raw_model,
            optimizer=optimizer,
            device=device,
            gpu=gpu,
            fingerprints=fingerprints,
            tokens_per_step=tokens_per_step,
            total_steps=max_steps,
        )

        global_step = restored["global_step"]

        best_validation_loss = restored[
            "best_validation_loss"
        ]

        history = restored["history"]

        validation_history = restored[
            "validation_history"
        ]

        if rank == 0:
            print(
                f"Recovered from {recovered['source']} "
                f"at step {global_step:,}",
                flush=True,
            )

        del recovered, state, restored

    if not global_step < stop_at_step <= max_steps:
        raise ValueError(
            f"Invalid stopping point: "
            f"current={global_step}, "
            f"stop={stop_at_step}, "
            f"maximum={max_steps}"
        )

    initial_step = global_step

    total_train_seconds = sum(
        item["elapsed_seconds"]
        for item in history
    )

    total_validation_seconds = sum(
        item.get("elapsed_seconds", 0.0)
        for item in validation_history
    )

    def train_step(step):
        model.train()

        learning_rate = cosine_learning_rate(
            step=step - continuation_start,
            total_steps=schedule_steps,
            warmup_steps=warmup_steps,
            peak_lr=training["learning_rate"],
            min_lr=training["min_learning_rate"],
        )

        set_optimizer_learning_rate(
            optimizer,
            learning_rate,
        )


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
            "learning_rate": learning_rate,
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



    def save_checkpoint(
        completed_step,
        is_best=False,
        milestone=None,
    ):
        state = collect_distributed_state(
            raw_model=raw_model,
            optimizer=optimizer,
            device=device,
            gpu=gpu,
            global_step=completed_step,
            tokens_per_step=tokens_per_step,
            fingerprints=fingerprints,
            best_validation_loss=best_validation_loss,
            history=history,
            validation_history=validation_history,
        )

        status = [None]

        if rank == 0:
            try:
                payload = serialize_checkpoint(state)

                result = ray.get(
                    coordinator.save_latest.remote(
                        payload
                    )
                )

                if is_best:
                    ray.get(
                        coordinator.save_named.remote(
                            "best",
                            payload,
                        )
                    )

                if milestone is not None:
                    ray.get(
                        coordinator.save_named.remote(
                            f"milestone_{milestone:03d}",
                            payload,
                        )
                    )
                if config["checkpoint"]["export_inference"]:
                    export_names = []

                    if is_best:
                        export_names.append("best")

                    if milestone is not None:
                        export_names.append(
                            f"milestone_{milestone:03d}"
                        )

                    if (
                        completed_step == max_steps
                        and config["checkpoint"]["save_final"]
                    ):
                        export_names.append("final")

                    if export_names:
                        inference_state = (
                            build_inference_state(
                                checkpoint_state=state,
                                config=config,
                            )
                        )

                        inference_payload = (
                            serialize_inference(
                                inference_state
                            )
                        )

                        for export_name in export_names:
                            exported = ray.get(
                                coordinator.save_inference.remote(
                                    export_name,
                                    inference_payload,
                                )
                            )

                            print(
                                f"Inference exported | "
                                f"name={export_name} | "
                                f"size="
                                f"{exported['bytes'] / 1024**2:.2f} MiB",
                                flush=True,
                            )

                        del inference_state
                        del inference_payload


                print(
                    f"Checkpoint saved | "
                    f"step={completed_step:,} | "
                    f"size={result['bytes'] / 1024**2:.2f} MiB",
                    flush=True,
                )

                status[0] = {"success": True}

            except Exception as error:
                status[0] = {
                    "success": False,
                    "error": str(error),
                }

        dist.broadcast_object_list(
            status,
            src=0,
        )

        if not status[0]["success"]:
            raise RuntimeError(
                f"Checkpoint save failed: "
                f"{status[0]['error']}"
            )


    # Warmup

    checkpoint_config = config["checkpoint"]

    milestones = {
        math.ceil(max_steps * percent / 100): percent
        for percent in checkpoint_config[
            "milestone_percentages"
        ]
    }

    dist.barrier()
    torch.cuda.synchronize()

    torch.cuda.reset_peak_memory_stats()

    experiment_start = time.perf_counter()

    for step in range(
        initial_step + 1,
        stop_at_step + 1,
    ):
        metrics = train_step(step - 1)

        global_step = step

        total_train_seconds += (
            metrics["elapsed_seconds"]
        )

        metrics.update({
            "step": step,
            "tokens": tokens_per_step,
            "tokens_seen": (
                step * tokens_per_step
            ),
            "tokens_per_second": (
                tokens_per_step
                / metrics["elapsed_seconds"]
            ),
        })

        history.append(metrics)

        if rank == 0 and (
            step == initial_step + 1
            or step % training["log_interval"] == 0
            or step == stop_at_step
        ):
            print(
                f"Step {step:,}/{max_steps:,} | "
                f"loss={metrics['loss']:.4f} | "
                f"lr={metrics['learning_rate']:.8f} | "
                f"tokens/s="
                f"{metrics['tokens_per_second']:,.1f} | "
                f"progress={100 * step / max_steps:.2f}%",
                flush=True,
            )

        is_best = False

        milestone = milestones.get(step)

        should_evaluate = (
            step % training["eval_interval"] == 0
            or milestone is not None
            or step == max_steps
        )

        if should_evaluate:
            validation_start = time.perf_counter()

            val = evaluate()

            validation_seconds = (
                time.perf_counter()
                - validation_start
            )

            total_validation_seconds += (
                validation_seconds
            )

            val["step"] = step

            val["elapsed_seconds"] = (
                validation_seconds
            )

            validation_history.append(val)

            if not math.isfinite(
                val["validation_loss"]
            ):
                raise RuntimeError(
                    "Non-finite validation loss"
                )

            if (
                val["validation_loss"]
                < best_validation_loss
            ):
                best_validation_loss = (
                    val["validation_loss"]
                )

                is_best = True

            if rank == 0:
                print(
                    f"Validation {step:,} | "
                    f"loss={val['validation_loss']:.4f} | "
                    f"perplexity={val['perplexity']:.2f} | "
                    f"best={best_validation_loss:.4f}",
                    flush=True,
                )

        should_checkpoint = (
            step % training["checkpoint_interval"] == 0
            or milestone is not None
            or step == stop_at_step
            or (
                is_best
                and checkpoint_config["save_best"]
            )
        )

        if should_checkpoint:
            save_checkpoint(
                completed_step=step,
                is_best=(
                    is_best
                    and checkpoint_config["save_best"]
                ),
                milestone=milestone,
            )


    dist.barrier()
    torch.cuda.synchronize()

    wall_seconds = (
        time.perf_counter() - experiment_start
    )


    segment_tokens = (
        global_step - initial_step
    ) * tokens_per_step

    worker_metrics = {
        **worker_info,
        "initial_step": initial_step,
        "completed_step": global_step,
        "segment_tokens": segment_tokens,
        "training_seconds": total_train_seconds,
        "validation_seconds": total_validation_seconds,
        "segment_wall_seconds": wall_seconds,
        "segment_tokens_per_second": (
            segment_tokens / wall_seconds
        ),
        "peak_allocated_mib": (
            torch.cuda.max_memory_allocated()
            / 1024**2
        ),
        "peak_reserved_mib": (
            torch.cuda.max_memory_reserved()
            / 1024**2
        ),
    }

    all_worker_metrics = [None] * world_size

    dist.all_gather_object(
        all_worker_metrics,
        worker_metrics,
    )

    if rank == 0:
        print(
            "\nTRAINING SEGMENT COMPLETE",
            flush=True,
        )

        print(
            json.dumps(
                all_worker_metrics,
                indent=2,
            ),
            flush=True,
        )

    dist.barrier()


def main():
    import re
    import math

    parser = argparse.ArgumentParser(
        description="OptiWeave resumable LLM training"
    )

    parser.add_argument(
        "--config",
        required=True,
    )

    parser.add_argument(
        "--run-name",
        default=None,
    )

    parser.add_argument(
        "--resume",
        action="store_true",
    )

    parser.add_argument(
        "--stop-at-step",
        type=int,
        default=None,
    )

    args = parser.parse_args()

    config = json.loads(
        Path(args.config).read_text()
    )

    training = config["training"]
    distributed = config["distributed"]
    checkpoint = config["checkpoint"]

    max_steps = training["max_steps"]

    run_name = (
        args.run_name
        or checkpoint["run_name"]
    )

    if not re.fullmatch(
        r"[A-Za-z0-9_-]+",
        run_name,
    ):
        raise ValueError("Invalid run name")

    stop_at_step = (
        args.stop_at_step
        if args.stop_at_step is not None
        else max_steps
    )

    if not 1 <= stop_at_step <= max_steps:
        raise ValueError(
            "Invalid stopping point"
        )

    tokens_per_step = (
        training["global_batch_size"]
        * config["model"]["block_size"]
    )

    if training["lr_schedule"] != "cosine":
        raise ValueError(
            "Unsupported learning rate schedule"
        )

    expected_steps = math.ceil(
        training["target_tokens"]
        / tokens_per_step
    )

    if expected_steps != max_steps:
        raise ValueError(
            "Training token budget mismatch"
        )

    # Include GPU allocation order in the fingerprint
    # because it determines global sample assignment.
    config_hash = config_fingerprint({
        "config": config,
        "gpu_order": list(
            distributed["allocations"]
        ),
    })

    manifest = build_dataset_manifest(
        dataset_root=config["dataset_root"],
        expected_vocab_size=config["model"][
            "vocab_size"
        ],
    )

    fingerprints = {
        "config_sha256": config_hash,
        "dataset_sha256": manifest[
            "dataset_sha256"
        ],
        "tokenizer_sha256": manifest[
            "tokenizer_sha256"
        ],
    }

    checkpoint_dir = (
        Path(checkpoint["root"])
        / run_name
    )

    if args.resume:
        if not checkpoint_dir.is_dir():
            raise RuntimeError(
                f"Run does not exist: {run_name}"
            )
    elif (
        checkpoint_dir.exists()
        and any(checkpoint_dir.iterdir())
    ):
        raise RuntimeError(
            f"Run already exists: {run_name}. "
            "Use --resume or a new run name."
        )

    print("\nOPT IWEAVE RESUMABLE TRAINING".replace(
        "OPT IWEAVE", "OPTIWEAVE"
    ))

    print(f"Run: {run_name}")
    print(f"Resume: {args.resume}")
    print(f"Total steps: {max_steps:,}")
    print(f"Stop at step: {stop_at_step:,}")
    print(f"Tokens per step: {tokens_per_step:,}")
    print(f"Checkpoint directory: {checkpoint_dir}")

    print(
        json.dumps(fingerprints, indent=2)
    )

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
                "*.pt",
            ],
        },
    )

    coordinator = None

    try:
        coordinator = create_checkpoint_coordinator(
            str(checkpoint_dir)
        )

        status = ray.get(
            coordinator.status.remote()
        )

        print(
            json.dumps(status, indent=2)
        )

        if args.resume:
            from optiweave.llm.training_state import (
                validate_checkpoint,
            )

            recovered = ray.get(
                coordinator.load_recovery.remote()
            )

            state = deserialize_checkpoint(
                recovered["payload"]
            )

            validate_checkpoint(
                state=state,
                config_sha256=fingerprints[
                    "config_sha256"
                ],
                dataset_sha256=fingerprints[
                    "dataset_sha256"
                ],
                tokenizer_sha256=fingerprints[
                    "tokenizer_sha256"
                ],
                tokens_per_step=tokens_per_step,
                total_steps=max_steps,
            )

            if state["global_step"] >= stop_at_step:
                raise ValueError(
                    "Stopping point must exceed "
                    "the recovered global step"
                )

            print(
                f"Recovery checkpoint: "
                f"{recovered['source']} | "
                f"step={state['global_step']:,}"
            )

            del recovered, state

        worker_config = {
            **config,
            "_execution": {
                "resume": args.resume,
                "stop_at_step": stop_at_step,
                "coordinator": coordinator,
                "fingerprints": fingerprints,
            },
        }

        trainer = TorchTrainer(
            train_loop_per_worker=train_worker,
            train_loop_config=worker_config,
            scaling_config=ScalingConfig(
                num_workers=distributed[
                    "num_workers"
                ],
                use_gpu=distributed["use_gpu"],
                resources_per_worker={
                    "CPU": 2,
                },
            ),
            torch_config=TorchConfig(
                backend="nccl",
                timeout_s=300,
            ),
        )

        trainer.fit()

        recovered = ray.get(
            coordinator.load_recovery.remote()
        )

        state = deserialize_checkpoint(
            recovered["payload"]
        )

        if state["global_step"] != stop_at_step:
            raise RuntimeError(
                "Final checkpoint step mismatch"
            )

        history = state["history"]

        validation_history = state[
            "validation_history"
        ]

        total_train_seconds = sum(
            item["elapsed_seconds"]
            for item in history
        )

        latest_validation = (
            validation_history[-1]
            if validation_history
            else {}
        )

        best_loss = state[
            "best_validation_loss"
        ]

        summary = {
            "experiment": config["experiment"],
            "run_name": run_name,
            "completed": (
                state["global_step"] == max_steps
            ),
            "completed_steps": state["global_step"],
            "target_steps": max_steps,
            "total_tokens": state["tokens_seen"],
            "target_tokens": training["target_tokens"],
            "progress_percent": (
                100 * state["global_step"] / max_steps
            ),
            "initial_loss": history[0]["loss"],
            "final_loss": history[-1]["loss"],
            "final_learning_rate": history[-1][
                "learning_rate"
            ],
            "final_validation_loss": (
                latest_validation.get(
                    "validation_loss"
                )
            ),
            "final_perplexity": (
                latest_validation.get(
                    "perplexity"
                )
            ),
            "best_validation_loss": (
                best_loss
                if math.isfinite(best_loss)
                else None
            ),
            "training_seconds": total_train_seconds,
            "tokens_per_second": (
                state["tokens_seen"]
                / total_train_seconds
            ),
            **fingerprints,
        }

        output = (
            Path("results/llm")
            / run_name
        )

        output.mkdir(
            parents=True,
            exist_ok=True,
        )

        (output / "config.json").write_text(
            json.dumps(config, indent=2)
        )

        (output / "metrics.json").write_text(
            json.dumps({
                "summary": summary,
                "history": history,
                "validation_history": (
                    validation_history
                ),
            }, indent=2, allow_nan=False)
        )

        print("\nFINAL SUMMARY")

        print(
            json.dumps(summary, indent=2)
        )

        print(
            f"Results saved to {output}"
        )

        print(
            f"Checkpoints saved to {checkpoint_dir}"
        )

    finally:
        if coordinator is not None:
            ray.kill(coordinator)

        ray.shutdown()


if __name__ == "__main__":
    main()
