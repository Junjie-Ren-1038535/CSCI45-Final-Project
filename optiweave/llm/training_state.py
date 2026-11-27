
import hashlib
import json
import random

import numpy as np
import torch


CHECKPOINT_VERSION = 1


def config_fingerprint(config):
    payload = json.dumps(
        config,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")

    return hashlib.sha256(payload).hexdigest()


def file_fingerprint(path):
    digest = hashlib.sha256()

    with open(path, "rb") as file:
        for chunk in iter(
            lambda: file.read(1024 * 1024),
            b"",
        ):
            digest.update(chunk)

    return digest.hexdigest()


def capture_rng_state(device=None):
    state = {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch_cpu": torch.get_rng_state(),
        "torch_cuda": None,
    }

    if device is not None:
        device = torch.device(device)

        if device.type == "cuda":
            state["torch_cuda"] = (
                torch.cuda.get_rng_state(device)
            )

    return state


def restore_rng_state(state, device=None):
    random.setstate(state["python"])

    np.random.set_state(state["numpy"])

    torch.set_rng_state(
        state["torch_cpu"].cpu()
    )

    if state["torch_cuda"] is not None:
        if device is None:
            raise ValueError(
                "CUDA device required for RNG restoration"
            )

        device = torch.device(device)

        if device.type != "cuda":
            raise ValueError(
                "Expected a CUDA device"
            )

        torch.cuda.set_rng_state(
            state["torch_cuda"].cpu(),
            device=device,
        )


def move_state_to_cpu(value):
    if isinstance(value, torch.Tensor):
        return value.detach().cpu()

    if isinstance(value, dict):
        return {
            key: move_state_to_cpu(item)
            for key, item in value.items()
        }

    if isinstance(value, list):
        return [
            move_state_to_cpu(item)
            for item in value
        ]

    if isinstance(value, tuple):
        return tuple(
            move_state_to_cpu(item)
            for item in value
        )

    return value


def validate_checkpoint(
    state,
    config_sha256,
    dataset_sha256,
    tokenizer_sha256,
    tokens_per_step,
    total_steps,
):
    expected = {
        "checkpoint_version": CHECKPOINT_VERSION,
        "config_sha256": config_sha256,
        "dataset_sha256": dataset_sha256,
        "tokenizer_sha256": tokenizer_sha256,
    }

    for key, value in expected.items():
        if state.get(key) != value:
            raise ValueError(
                f"Checkpoint compatibility mismatch: {key}"
            )

    step = state["global_step"]

    if type(step) is not int:
        raise ValueError(
            "Invalid checkpoint step type"
        )

    if not 0 <= step <= total_steps:
        raise ValueError(
            f"Invalid checkpoint step: {step}"
        )

    expected_tokens = step * tokens_per_step

    if state["tokens_seen"] != expected_tokens:
        raise ValueError(
            "Checkpoint token count mismatch"
        )

    required = {
        "model_state_dict",
        "optimizer_state_dict",
        "rng_states",
        "best_validation_loss",
        "history",
        "validation_history",
    }

    missing = required - state.keys()

    if missing:
        raise ValueError(
            f"Missing checkpoint fields: {sorted(missing)}"
        )

    return True
