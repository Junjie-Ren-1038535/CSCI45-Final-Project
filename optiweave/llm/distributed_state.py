
import torch
import torch.distributed as dist

from optiweave.llm.training_state import (
    CHECKPOINT_VERSION,
    capture_rng_state,
    restore_rng_state,
    move_state_to_cpu,
    validate_checkpoint,
)


def collect_distributed_state(
    raw_model,
    optimizer,
    device,
    gpu,
    global_step,
    tokens_per_step,
    fingerprints,
    best_validation_loss,
    history,
    validation_history,
):
    rank = dist.get_rank()
    world_size = dist.get_world_size()

    local_rng = {
        "gpu": gpu,
        "state": capture_rng_state(device),
    }

    gathered_rng = [None] * world_size

    dist.all_gather_object(
        gathered_rng,
        local_rng,
    )

    rng_states = {
        item["gpu"]: item["state"]
        for item in gathered_rng
    }

    if len(rng_states) != world_size:
        raise RuntimeError(
            "GPU identities must be unique"
        )

    if rank != 0:
        return None

    return {
        "checkpoint_version": CHECKPOINT_VERSION,
        "config_sha256": fingerprints[
            "config_sha256"
        ],
        "dataset_sha256": fingerprints[
            "dataset_sha256"
        ],
        "tokenizer_sha256": fingerprints[
            "tokenizer_sha256"
        ],
        "global_step": global_step,
        "tokens_seen": (
            global_step * tokens_per_step
        ),
        "model_state_dict": move_state_to_cpu(
            raw_model.state_dict()
        ),
        "optimizer_state_dict": move_state_to_cpu(
            optimizer.state_dict()
        ),
        "rng_states": rng_states,
        "best_validation_loss": best_validation_loss,
        "history": history,
        "validation_history": validation_history,
    }


def restore_distributed_state(
    state,
    raw_model,
    optimizer,
    device,
    gpu,
    fingerprints,
    tokens_per_step,
    total_steps,
):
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
        total_steps=total_steps,
    )

    if gpu not in state["rng_states"]:
        raise RuntimeError(
            f"No saved RNG state for GPU: {gpu}"
        )

    raw_model.load_state_dict(
        state["model_state_dict"],
        strict=True,
    )

    optimizer.load_state_dict(
        state["optimizer_state_dict"]
    )

    # PyTorch restores optimizer tensors according
    # to their associated parameter devices.
    # AdamW step counters may legitimately remain
    # on the CPU.

    dist.barrier()

    # Restore RNG after model and optimizer
    # initialization and distributed setup.
    restore_rng_state(
        state["rng_states"][gpu],
        device=device,
    )

    return {
        "global_step": state["global_step"],
        "tokens_seen": state["tokens_seen"],
        "best_validation_loss": state[
            "best_validation_loss"
        ],
        "history": state["history"],
        "validation_history": state[
            "validation_history"
        ],
    }
