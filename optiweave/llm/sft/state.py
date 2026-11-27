
import torch.distributed as dist

from optiweave.llm.training_state import (
    capture_rng_state,
    restore_rng_state,
    move_state_to_cpu,
)


SFT_CHECKPOINT_VERSION = 1


def collect_sft_state(
    raw_model,
    optimizer,
    device,
    gpu,
    global_step,
    fingerprints,
    best_validation_loss,
    history,
    validation_history,
):

    local_rng = {
        "gpu": gpu,
        "state": capture_rng_state(device),
    }

    gathered = [None] * dist.get_world_size()

    dist.all_gather_object(
        gathered,
        local_rng,
    )

    rng_states = {
        item["gpu"]: item["state"]
        for item in gathered
    }

    if len(rng_states) != dist.get_world_size():
        raise RuntimeError("Duplicate GPU identities")

    if dist.get_rank() != 0:
        return None

    return {
        "checkpoint_version": SFT_CHECKPOINT_VERSION,
        "checkpoint_type": "instruction_sft",
        **fingerprints,
        "global_step": global_step,
        "tokens_seen": sum(
            item["supervised_tokens"]
            for item in history
        ),
        "processed_positions": sum(
            item["processed_positions"]
            for item in history
        ),
        "examples_seen": sum(
            item["examples"]
            for item in history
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


def validate_sft_state(
    state,
    fingerprints,
    total_steps,
):

    if state.get("checkpoint_type") != "instruction_sft":
        raise ValueError("Invalid SFT checkpoint type")

    if state.get("checkpoint_version") != SFT_CHECKPOINT_VERSION:
        raise ValueError("Unsupported checkpoint version")

    for key, expected in fingerprints.items():

        if state.get(key) != expected:
            raise ValueError(
                f"Checkpoint fingerprint mismatch: {key}"
            )

    step = state["global_step"]

    if type(step) is not int or not 0 <= step <= total_steps:
        raise ValueError("Invalid checkpoint step")

    history = state["history"]

    if len(history) != step:
        raise ValueError("Training history length mismatch")

    for key, metric in [
        ("tokens_seen", "supervised_tokens"),
        ("processed_positions", "processed_positions"),
        ("examples_seen", "examples"),
    ]:

        expected = sum(
            item[metric]
            for item in history
        )

        if state[key] != expected:
            raise ValueError(
                f"Checkpoint accounting mismatch: {key}"
            )

    return True


def restore_sft_state(
    state,
    raw_model,
    optimizer,
    device,
    gpu,
    fingerprints,
    total_steps,
):

    validate_sft_state(
        state,
        fingerprints,
        total_steps,
    )

    raw_model.load_state_dict(
        state["model_state_dict"],
        strict=True,
    )

    optimizer.load_state_dict(
        state["optimizer_state_dict"]
    )

    dist.barrier()

    restore_rng_state(
        state["rng_states"][gpu],
        device=device,
    )

    return {
        "global_step": state["global_step"],
        "history": state["history"],
        "validation_history": state["validation_history"],
        "best_validation_loss": state["best_validation_loss"],
    }
