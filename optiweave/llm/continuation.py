
import argparse
import hashlib
import json
import math
import os
import re
import tempfile
from pathlib import Path

from optiweave.llm.checkpoint_coordinator import (
    deserialize_checkpoint,
    serialize_checkpoint,
)

from optiweave.llm.training_state import (
    config_fingerprint,
    validate_checkpoint,
)

from optiweave.llm.dataset_fingerprint import (
    build_dataset_manifest,
)


MAGIC = b"OWCKPT01"


def fingerprint(config):

    return config_fingerprint({
        "config": config,
        "gpu_order": list(
            config["distributed"]["allocations"]
        ),
    })


def read_checkpoint(path):

    data = path.read_bytes()

    if data[:8] != MAGIC:
        raise ValueError("Invalid checkpoint header")

    digest = data[8:40]
    payload = data[40:]

    if hashlib.sha256(payload).digest() != digest:
        raise ValueError("Checkpoint checksum mismatch")

    return deserialize_checkpoint(payload)


def write_checkpoint(path, state):

    payload = serialize_checkpoint(state)

    packed = (
        MAGIC
        + hashlib.sha256(payload).digest()
        + payload
    )

    fd, temporary = tempfile.mkstemp(
        dir=path.parent,
        prefix=".continuation_",
    )

    try:

        with os.fdopen(fd, "wb") as file:

            file.write(packed)
            file.flush()
            os.fsync(file.fileno())

        os.replace(temporary, path)

        directory_fd = os.open(
            path.parent,
            os.O_RDONLY,
        )

        try:
            os.fsync(directory_fd)
        finally:
            os.close(directory_fd)

    finally:

        if os.path.exists(temporary):
            os.unlink(temporary)


def validate_compatibility(source, target):

    for key in [
        "model",
        "dataset_root",
        "distributed",
    ]:

        if source[key] != target[key]:
            raise ValueError(
                f"Incompatible configuration: {key}"
            )

    if list(source["distributed"]["allocations"]) != list(
        target["distributed"]["allocations"]
    ):
        raise ValueError("GPU allocation order changed")

    for key in [
        "global_batch_size",
        "micro_batch_size",
        "seed",
        "precision",
        "weight_decay",
        "beta1",
        "beta2",
        "grad_clip",
    ]:

        if source["training"][key] != target["training"][key]:
            raise ValueError(
                f"Incompatible training setting: {key}"
            )

    continuation = target["continuation"]

    if not continuation["preserve_optimizer"]:
        raise ValueError("Optimizer preservation required")

    if not continuation["preserve_rng"]:
        raise ValueError("RNG preservation required")


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--source-config",
        required=True,
    )

    parser.add_argument(
        "--config",
        required=True,
    )

    parser.add_argument(
        "--run-name",
        default=None,
    )

    args = parser.parse_args()

    source = json.loads(
        Path(args.source_config).read_text()
    )

    target = json.loads(
        Path(args.config).read_text()
    )

    validate_compatibility(source, target)

    continuation = target["continuation"]
    training = target["training"]

    run_name = (
        args.run_name
        or target["checkpoint"]["run_name"]
    )

    source_run = continuation["source_run"]
    source_name = continuation["source_checkpoint"]

    for name in [run_name, source_run, source_name]:

        if not re.fullmatch(r"[A-Za-z0-9_-]+", name):
            raise ValueError("Invalid checkpoint name")

    if source_run != source["checkpoint"]["run_name"]:
        raise ValueError("Source run mismatch")

    source_path = (
        Path(source["checkpoint"]["root"])
        / source_run
        / f"{source_name}.pt"
    )

    destination = (
        Path(target["checkpoint"]["root"])
        / run_name
    )

    if destination.resolve() == source_path.parent.resolve():
        raise ValueError("Cannot overwrite source run")

    if destination.exists() and any(destination.iterdir()):
        raise RuntimeError(
            f"Destination already contains files: {destination}"
        )

    tokens_per_step = (
        training["global_batch_size"]
        * target["model"]["block_size"]
    )

    manifest = build_dataset_manifest(
        dataset_root=target["dataset_root"],
        expected_vocab_size=target["model"]["vocab_size"],
    )

    state = read_checkpoint(source_path)

    validate_checkpoint(
        state=state,
        config_sha256=fingerprint(source),
        dataset_sha256=manifest["dataset_sha256"],
        tokenizer_sha256=manifest["tokenizer_sha256"],
        tokens_per_step=tokens_per_step,
        total_steps=source["training"]["max_steps"],
    )

    start_step = continuation["start_step"]

    if state["global_step"] != start_step:
        raise ValueError("Starting step mismatch")

    if state["tokens_seen"] != continuation["start_tokens"]:
        raise ValueError("Starting token count mismatch")

    if start_step != source["training"]["max_steps"]:
        raise ValueError("Source training is incomplete")

    if len(state["history"]) != start_step:
        raise ValueError("Incomplete training history")

    if training["max_steps"] <= start_step:
        raise ValueError("Invalid continuation target")

    expected_steps = math.ceil(
        training["target_tokens"] / tokens_per_step
    )

    if expected_steps != training["max_steps"]:
        raise ValueError("Target token budget mismatch")

    old_hash = state["config_sha256"]
    old_best_loss = state["best_validation_loss"]

    state["config_sha256"] = fingerprint(target)

    # Best checkpoint selection starts again for this stage.
    # Original validation history remains preserved.
    state["best_validation_loss"] = float("inf")

    validate_checkpoint(
        state=state,
        config_sha256=fingerprint(target),
        dataset_sha256=manifest["dataset_sha256"],
        tokenizer_sha256=manifest["tokenizer_sha256"],
        tokens_per_step=tokens_per_step,
        total_steps=training["max_steps"],
    )

    destination.mkdir(
        parents=True,
        exist_ok=True,
    )

    output = destination / "latest.pt"

    write_checkpoint(output, state)

    metadata = {
        "source_checkpoint": str(source_path),
        "source_config_sha256": old_hash,
        "target_config_sha256": state["config_sha256"],
        "source_best_validation_loss": old_best_loss,
        "start_step": state["global_step"],
        "start_tokens": state["tokens_seen"],
        "target_steps": training["max_steps"],
        "target_tokens": training["target_tokens"],
        "optimizer_preserved": True,
        "rng_preserved": True,
        "history_preserved": True,
        "best_validation_reset": True,
    }

    (destination / "continuation.json").write_text(
        json.dumps(metadata, indent=2) + "\n"
    )

    print(json.dumps(metadata, indent=2))

    print(f"\nCheckpoint initialized: {output}")
    print("PASS: Continuation checkpoint migration")


if __name__ == "__main__":
    main()
