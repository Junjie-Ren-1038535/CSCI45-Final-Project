
import argparse
import hashlib
import io
import json
import math
import re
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

from optiweave.llm.lr_schedule import (
    cosine_learning_rate,
    set_optimizer_learning_rate,
)


def train_worker(config):

    import random
    import socket
    import time

    import numpy as np
    import torch
    import torch.distributed as dist

    from contextlib import nullcontext

    from torch.nn.parallel import (
        DistributedDataParallel as DDP,
    )

    from torch.distributed.algorithms.ddp_comm_hooks import (
        default_hooks,
    )

    from ray.train.torch import get_device

    from optiweave.llm.model import GPT
    from optiweave.llm.model_config import ModelConfig

    from optiweave.llm.sft.sampler import (
        InstructionBatchSampler,
    )

    from optiweave.llm.sft.allocation import (
        split_batch,
    )

    from optiweave.llm.sft.loss import (
        masked_loss_sum,
        global_token_count,
        distributed_backward_loss,
    )

    from optiweave.llm.sft.state import (
        collect_sft_state,
        restore_sft_state,
    )

    training = config["training"]
    distributed = config["distributed"]
    execution = config["_execution"]

    rank = dist.get_rank()
    world_size = dist.get_world_size()

    device = get_device()
    torch.cuda.set_device(device)

    gpu = torch.cuda.get_device_name(device)

    seed = config["seed"]

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

    payload = ray.get(execution["payload_ref"])

    for name, expected in execution["payload_hashes"].items():

        actual = hashlib.sha256(
            payload[name]
        ).hexdigest()

        if actual != expected:
            raise RuntimeError(
                f"Payload mismatch: {name}"
            )

    def load_arrays(name):

        with np.load(
            io.BytesIO(payload[name]),
            allow_pickle=False,
        ) as data:

            return (
                data["input_ids"],
                data["labels"],
            )

    train_x, train_y = load_arrays("train")
    val_x, val_y = load_arrays("validation")

    base = torch.load(
        io.BytesIO(payload["checkpoint"]),
        map_location="cpu",
        weights_only=True,
    )

    raw_model = GPT(
        ModelConfig(**base["model_config"])
    )

    raw_model.load_state_dict(
        base["model_state_dict"],
        strict=True,
    )

    raw_model = raw_model.to(device)

    del base, payload

    model = DDP(
        raw_model,
        device_ids=[device.index],
        broadcast_buffers=False,
        gradient_as_bucket_view=True,
        bucket_cap_mb=25,
    )

    communication = distributed[
        "communication_precision"
    ]

    if communication == "fp16":

        model.register_comm_hook(
            state=None,
            hook=default_hooks.fp16_compress_hook,
        )

    elif communication != "fp32":
        raise ValueError("Unsupported communication")

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=training["learning_rate"],
        weight_decay=training["weight_decay"],
        betas=(
            training["beta1"],
            training["beta2"],
        ),
    )

    allocations = distributed["allocations"]

    gpu_order = list(allocations)

    capacities = [
        allocations[name]["batch_size"]
        for name in gpu_order
    ]

    gpu_index = gpu_order.index(gpu)

    micro_batch = allocations[gpu][
        "micro_batch_size"
    ]

    global_batch = training["global_batch_size"]

    if sum(capacities) != global_batch:
        raise ValueError("Allocation mismatch")

    worker_info = {
        "rank": rank,
        "host": socket.gethostname(),
        "gpu": gpu,
        "batch_size": capacities[gpu_index],
        "micro_batch_size": micro_batch,
    }

    workers = [None] * world_size

    dist.all_gather_object(
        workers,
        worker_info,
    )

    if sorted(w["gpu"] for w in workers) != sorted(gpu_order):
        raise RuntimeError("Unexpected GPU configuration")

    if rank == 0:
        print(json.dumps(workers, indent=2), flush=True)

    sampler = InstructionBatchSampler(
        train_y,
        batch_size=global_batch,
        seed=seed,
        bucket_multiplier=training["bucket_multiplier"],
        length_aware=training["length_aware_batching"],
    )

    steps_per_epoch = len(sampler)

    max_steps = training["max_steps"]

    stop_at_step = execution["stop_at_step"]

    coordinator = execution["coordinator"]

    fingerprints = execution["fingerprints"]

    global_step = 0
    history = []
    validation_history = []
    best_validation_loss = float("inf")

    if execution["resume"]:

        recovered = ray.get(
            coordinator.load_recovery.remote()
        )

        state = deserialize_checkpoint(
            recovered["payload"]
        )

        restored = restore_sft_state(
            state,
            raw_model,
            optimizer,
            device,
            gpu,
            fingerprints,
            max_steps,
        )

        global_step = restored["global_step"]
        history = restored["history"]

        validation_history = restored[
            "validation_history"
        ]

        best_validation_loss = restored[
            "best_validation_loss"
        ]

        del state, recovered, restored

    if not global_step < stop_at_step <= max_steps:
        raise ValueError("Invalid stopping point")

    def make_batch(inputs, labels, indices):

        x = inputs[indices]
        y = labels[indices]

        if training["dynamic_padding"]:

            positions = np.arange(
                y.shape[1]
            )[None, :]

            length = int(
                np.where(
                    y != -100,
                    positions + 1,
                    0,
                ).max()
            )

            length = min(
                ((length + 7) // 8) * 8,
                x.shape[1],
            )

            x = x[:, :length]
            y = y[:, :length]

        x = torch.from_numpy(
            x.astype(np.int64)
        ).to(device)

        y = torch.from_numpy(
            y.astype(np.int64)
        ).to(device)

        return x, y

    def local_indices(indices):

        return split_batch(
            indices,
            capacities,
        )[gpu_index]

    def train_step(indices, step):

        model.train()

        lr = cosine_learning_rate(
            step=step,
            total_steps=max_steps,
            warmup_steps=training["warmup_steps"],
            peak_lr=training["learning_rate"],
            min_lr=training["min_learning_rate"],
        )

        set_optimizer_learning_rate(
            optimizer,
            lr,
        )

        torch.cuda.synchronize()
        start = time.perf_counter()

        indices_local = local_indices(indices)

        local_count = int(
            (train_y[indices_local] != -100).sum()
        )

        total_count = global_token_count(
            local_count,
            device,
        )

        optimizer.zero_grad(set_to_none=True)

        local_loss = torch.zeros(
            (),
            device=device,
            dtype=torch.float64,
        )

        processed = 0

        for offset in range(
            0,
            len(indices_local),
            micro_batch,
        ):

            end = min(
                offset + micro_batch,
                len(indices_local),
            )

            x, y = make_batch(
                train_x,
                train_y,
                indices_local[offset:end],
            )

            processed += x.numel()

            sync_context = (
                nullcontext()
                if end == len(indices_local)
                else model.no_sync()
            )

            with sync_context:

                logits, _ = model(x)

                loss_sum = masked_loss_sum(
                    logits,
                    y,
                )

                weighted_loss = distributed_backward_loss(
                    loss_sum,
                    total_count,
                )

                weighted_loss.backward()

                local_loss += loss_sum.detach().double()

            del x, y, logits, loss_sum, weighted_loss

        grad_norm = torch.nn.utils.clip_grad_norm_(
            model.parameters(),
            training["grad_clip"],
            error_if_nonfinite=True,
        )

        optimizer.step()

        dist.all_reduce(
            local_loss,
            op=dist.ReduceOp.SUM,
        )

        positions = torch.tensor(
            processed,
            device=device,
            dtype=torch.long,
        )

        dist.all_reduce(
            positions,
            op=dist.ReduceOp.SUM,
        )

        torch.cuda.synchronize()

        elapsed = torch.tensor(
            time.perf_counter() - start,
            device=device,
            dtype=torch.float64,
        )

        dist.all_reduce(
            elapsed,
            op=dist.ReduceOp.MAX,
        )

        elapsed = elapsed.item()

        loss = local_loss.item() / total_count

        if not math.isfinite(loss):
            raise RuntimeError("Non-finite training loss")

        return {
            "step": step + 1,
            "loss": loss,
            "learning_rate": lr,
            "gradient_norm": grad_norm.item(),
            "examples": len(indices),
            "supervised_tokens": total_count,
            "processed_positions": positions.item(),
            "elapsed_seconds": elapsed,
            "examples_per_second": len(indices) / elapsed,
            "supervised_tokens_per_second": total_count / elapsed,
            "processed_positions_per_second": positions.item() / elapsed,
        }

    @torch.no_grad()
    def evaluate():

        raw_model.eval()

        start = time.perf_counter()

        totals = torch.zeros(
            2,
            dtype=torch.float64,
            device=device,
        )

        # Every validation example is evaluated once.
        indices = np.arange(len(val_y))

        # Use raw_model, not DDP, for independent
        # validation forwards on each GPU.
        indices = indices[gpu_index::world_size]

        for offset in range(
            0,
            len(indices),
            micro_batch,
        ):

            x, y = make_batch(
                val_x,
                val_y,
                indices[offset:offset + micro_batch],
            )

            logits, _ = raw_model(x)

            totals[0] += masked_loss_sum(
                logits,
                y,
            ).double()

            totals[1] += (y != -100).sum()

            del x, y, logits

        dist.all_reduce(
            totals,
            op=dist.ReduceOp.SUM,
        )

        loss = (
            totals[0] / totals[1]
        ).item()

        if not math.isfinite(loss):
            raise RuntimeError("Non-finite validation loss")

        raw_model.train()

        return {
            "validation_loss": loss,
            "perplexity": math.exp(loss),
            "supervised_tokens": int(totals[1].item()),
            "elapsed_seconds": time.perf_counter() - start,
        }

    def save_checkpoint(step, is_best=False, epoch=None):

        state = collect_sft_state(
            raw_model,
            optimizer,
            device,
            gpu,
            step,
            fingerprints,
            best_validation_loss,
            history,
            validation_history,
        )

        status = [None]

        if rank == 0:

            try:

                checkpoint_payload = serialize_checkpoint(
                    state
                )

                ray.get(
                    coordinator.save_latest.remote(
                        checkpoint_payload
                    )
                )

                names = []

                if is_best:
                    names.append("best")

                if epoch is not None:
                    names.append(f"epoch_{epoch:03d}")

                if step == max_steps:
                    names.append("final")

                if names:

                    inference = build_inference_state(
                        state,
                        config,
                    )

                    inference["summary"].update({
                        "training_stage": "instruction_sft",
                        "pretraining_tokens": config["pretraining_tokens"],
                        "supervised_tokens": state["tokens_seen"],
                        "processed_positions": state["processed_positions"],
                        "examples_seen": state["examples_seen"],
                        "base_checkpoint_sha256": fingerprints[
                            "base_checkpoint_sha256"
                        ],
                    })

                    inference_payload = serialize_inference(
                        inference
                    )

                    for name in names:

                        ray.get(
                            coordinator.save_named.remote(
                                name,
                                checkpoint_payload,
                            )
                        )

                        ray.get(
                            coordinator.save_inference.remote(
                                name,
                                inference_payload,
                            )
                        )

                status[0] = {"success": True}

                print(
                    f"Checkpoint saved | step={step:,}",
                    flush=True,
                )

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
            raise RuntimeError(status[0]["error"])

    dist.barrier()

    torch.cuda.reset_peak_memory_stats()

    # Evaluate the original pretrained model
    # before performing any SFT updates.
    if global_step == 0:

        baseline = evaluate()
        baseline["step"] = 0

        validation_history.append(baseline)

        if rank == 0:
            print(
                "BASELINE VALIDATION:",
                json.dumps(baseline),
                flush=True,
            )

    initial_step = global_step

    for epoch in range(training["epochs"]):

        for batch_number, indices in enumerate(
            sampler.batches(epoch)
        ):

            step = (
                epoch * steps_per_epoch
                + batch_number
                + 1
            )

            if step <= initial_step:
                continue

            if step > stop_at_step:
                break

            metrics = train_step(
                indices,
                step - 1,
            )

            global_step = step

            metrics["epoch"] = epoch + 1

            history.append(metrics)

            if rank == 0 and (
                step == initial_step + 1
                or step % training["log_interval"] == 0
                or step == stop_at_step
            ):

                print(
                    f"Step {step:,}/{max_steps:,} | "
                    f"epoch={epoch + 1} | "
                    f"loss={metrics['loss']:.4f} | "
                    f"examples/s={metrics['examples_per_second']:.1f} | "
                    f"answer tokens/s="
                    f"{metrics['supervised_tokens_per_second']:,.1f}",
                    flush=True,
                )

            epoch_end = (
                step % steps_per_epoch == 0
            )

            is_best = False

            if (
                step % training["eval_interval"] == 0
                or epoch_end
                or step == stop_at_step
            ):

                validation = evaluate()
                validation["step"] = step

                validation_history.append(
                    validation
                )

                if validation["validation_loss"] < best_validation_loss:

                    best_validation_loss = validation[
                        "validation_loss"
                    ]

                    is_best = True

                if rank == 0:

                    print(
                        "VALIDATION:",
                        json.dumps(validation),
                        flush=True,
                    )

            if (
                step % training["checkpoint_interval"] == 0
                or epoch_end
                or is_best
                or step == stop_at_step
            ):

                save_checkpoint(
                    step,
                    is_best=is_best,
                    epoch=epoch + 1 if epoch_end else None,
                )

        if global_step >= stop_at_step:
            break

    worker_metrics = {
        **worker_info,
        "completed_step": global_step,
        "peak_allocated_mib": (
            torch.cuda.max_memory_allocated()
            / 1024**2
        ),
        "peak_reserved_mib": (
            torch.cuda.max_memory_reserved()
            / 1024**2
        ),
    }

    all_metrics = [None] * world_size

    dist.all_gather_object(
        all_metrics,
        worker_metrics,
    )

    if rank == 0:

        print(
            "WORKER METRICS:",
            json.dumps(all_metrics, indent=2),
            flush=True,
        )

    dist.barrier()


def main():

    import torch

    from optiweave.llm.sft.state import (
        validate_sft_state,
    )

    parser = argparse.ArgumentParser(
        description="OptiWeave distributed instruction fine-tuning"
    )

    parser.add_argument(
        "--config",
        required=True,
    )

    parser.add_argument(
        "--run-name",
        default="instruction_sft",
    )

    parser.add_argument(
        "--stop-at-step",
        type=int,
        default=None,
    )

    parser.add_argument(
        "--resume",
        action="store_true",
    )

    args = parser.parse_args()

    if not re.fullmatch(
        r"[A-Za-z0-9_-]+",
        args.run_name,
    ):
        raise ValueError("Invalid run name")

    config = json.loads(
        Path(args.config).read_text()
    )

    training = config["training"]

    root = Path(config["dataset_root"])

    manifest = json.loads(
        (root / "manifest.json").read_text()
    )

    payload = {
        "train": (root / "train.npz").read_bytes(),
        "validation": (root / "validation.npz").read_bytes(),
        "checkpoint": Path(
            config["base_checkpoint"]
        ).read_bytes(),
    }

    hashes = {
        name: hashlib.sha256(data).hexdigest()
        for name, data in payload.items()
    }

    for split in ("train", "validation"):

        if hashes[split] != manifest[split]["sha256"]:
            raise RuntimeError(
                f"Dataset fingerprint mismatch: {split}"
            )

    base = torch.load(
        io.BytesIO(payload["checkpoint"]),
        map_location="cpu",
        weights_only=True,
    )

    base_summary = base["summary"]

    if base_summary["tokenizer_sha256"] != manifest["tokenizer_sha256"]:
        raise RuntimeError("Tokenizer fingerprint mismatch")

    config["model"] = base["model_config"]

    config["pretraining_tokens"] = base_summary[
        "tokens_seen"
    ]

    del base

    steps_per_epoch = math.ceil(
        manifest["train"]["examples"]
        / training["global_batch_size"]
    )

    max_steps = (
        steps_per_epoch
        * training["epochs"]
    )

    training["max_steps"] = max_steps

    stop_at_step = (
        args.stop_at_step
        if args.stop_at_step is not None
        else max_steps
    )

    if not 1 <= stop_at_step <= max_steps:
        raise ValueError("Invalid stopping point")

    fingerprints = {
        "config_sha256": config_fingerprint({
            "config": config,
            "gpu_order": list(
                config["distributed"]["allocations"]
            ),
        }),
        "dataset_sha256": config_fingerprint({
            "train": hashes["train"],
            "validation": hashes["validation"],
        }),
        "tokenizer_sha256": manifest["tokenizer_sha256"],
        "base_checkpoint_sha256": hashes["checkpoint"],
    }

    checkpoint_dir = (
        Path(config["output_root"]).parent
        / args.run_name
    )

    if args.resume:

        if not checkpoint_dir.is_dir():
            raise RuntimeError("Recovery directory missing")

    elif (
        checkpoint_dir.exists()
        and any(checkpoint_dir.iterdir())
    ):

        raise RuntimeError(
            "Run already exists. Use --resume "
            "or choose another run name."
        )

    print("\nOPTIWEAVE INSTRUCTION FINE-TUNING")
    print("Run:", args.run_name)
    print("Training examples:", manifest["train"]["examples"])
    print("Steps per epoch:", steps_per_epoch)
    print("Total steps:", max_steps)
    print("Stop at step:", stop_at_step)
    print("Checkpoint directory:", checkpoint_dir)

    ray.init(
        address="auto",
        runtime_env={
            "working_dir": str(
                Path(__file__).resolve().parents[3]
            ),
            "excludes": [
                ".git/",
                "results/",
                "logs/",
                "checkpoints/",
                "**/__pycache__/",
                "*.bin",
                "*.parquet",
                "*.pt",
                "*.npz",
            ],
        },
    )

    coordinator = None

    try:

        payload_ref = ray.put(payload)

        coordinator = create_checkpoint_coordinator(
            str(checkpoint_dir)
        )

        print(
            json.dumps(
                ray.get(coordinator.status.remote()),
                indent=2,
            )
        )

        if args.resume:

            recovered = ray.get(
                coordinator.load_recovery.remote()
            )

            state = deserialize_checkpoint(
                recovered["payload"]
            )

            validate_sft_state(
                state,
                fingerprints,
                max_steps,
            )

            if state["global_step"] >= stop_at_step:
                raise ValueError(
                    "Stopping point must exceed recovery step"
                )

            print(
                "Recovering from step:",
                state["global_step"],
            )

            del state, recovered

        worker_config = {
            **config,
            "_execution": {
                "payload_ref": payload_ref,
                "payload_hashes": hashes,
                "coordinator": coordinator,
                "fingerprints": fingerprints,
                "stop_at_step": stop_at_step,
                "resume": args.resume,
            },
        }

        trainer = TorchTrainer(
            train_loop_per_worker=train_worker,
            train_loop_config=worker_config,
            scaling_config=ScalingConfig(
                num_workers=config["distributed"]["num_workers"],
                use_gpu=True,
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

        validate_sft_state(
            state,
            fingerprints,
            max_steps,
        )

        if state["global_step"] != stop_at_step:
            raise RuntimeError("Final checkpoint step mismatch")

        history = state["history"]

        validation = state["validation_history"]

        elapsed = sum(
            item["elapsed_seconds"]
            for item in history
        )

        fixed_positions = (
            state["examples_seen"]
            * config["model"]["block_size"]
        )

        summary = {
            "experiment": config["experiment"],
            "run_name": args.run_name,
            "completed": state["global_step"] == max_steps,
            "completed_steps": state["global_step"],
            "target_steps": max_steps,
            "pretraining_tokens": config["pretraining_tokens"],
            "examples_seen": state["examples_seen"],
            "supervised_tokens": state["tokens_seen"],
            "processed_positions": state["processed_positions"],
            "fixed_padding_positions": fixed_positions,
            "position_reduction_percent": 100 * (
                1 - state["processed_positions"] / fixed_positions
            ),
            "training_seconds": elapsed,
            "examples_per_second": state["examples_seen"] / elapsed,
            "supervised_tokens_per_second": state["tokens_seen"] / elapsed,
            "initial_training_loss": history[0]["loss"],
            "final_training_loss": history[-1]["loss"],
            "baseline_validation_loss": validation[0]["validation_loss"],
            "final_validation_loss": validation[-1]["validation_loss"],
            "best_validation_loss": state["best_validation_loss"],
            "final_perplexity": validation[-1]["perplexity"],
            **fingerprints,
        }

        output = (
            Path("results/llm/sft")
            / args.run_name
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
                "validation_history": validation,
            }, indent=2, allow_nan=False)
        )

        print("\nFINAL SUMMARY")

        print(
            json.dumps(summary, indent=2)
        )

    finally:

        if coordinator is not None:
            ray.kill(coordinator)

        ray.shutdown()


if __name__ == "__main__":
    main()
