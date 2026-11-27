
import random

import numpy as np
import torch

from optiweave.llm.training_state import (
    CHECKPOINT_VERSION,
    config_fingerprint,
    capture_rng_state,
    restore_rng_state,
    move_state_to_cpu,
    validate_checkpoint,
)


def main():
    # Test 1: Stable configuration fingerprint.

    config1 = {"a": 1, "b": 2}
    config2 = {"b": 2, "a": 1}

    assert (
        config_fingerprint(config1)
        == config_fingerprint(config2)
    )

    assert (
        config_fingerprint(config1)
        != config_fingerprint({"a": 2, "b": 2})
    )

    print("PASS: Configuration fingerprint")

    # Test 2: RNG recovery.

    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)

    rng_state = capture_rng_state()

    expected_python = random.random()
    expected_numpy = np.random.rand(10)
    expected_torch = torch.rand(10)

    restore_rng_state(rng_state)

    assert random.random() == expected_python

    assert np.array_equal(
        np.random.rand(10),
        expected_numpy,
    )

    assert torch.equal(
        torch.rand(10),
        expected_torch,
    )

    print("PASS: Python, NumPy and PyTorch RNG recovery")

    # Test 3: CPU-portable optimizer state.

    model = torch.nn.Linear(8, 4)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=3e-4,
    )

    loss = model(torch.ones(2, 8)).sum()
    loss.backward()
    optimizer.step()

    optimizer_state = move_state_to_cpu(
        optimizer.state_dict()
    )

    for parameter_state in optimizer_state["state"].values():
        for value in parameter_state.values():
            if isinstance(value, torch.Tensor):
                assert value.device.type == "cpu"

    print("PASS: CPU-portable optimizer state")

    # Test 4: Checkpoint compatibility.

    fingerprint = config_fingerprint(config1)

    state = {
        "checkpoint_version": CHECKPOINT_VERSION,
        "config_sha256": fingerprint,
        "dataset_sha256": "test_dataset",
        "tokenizer_sha256": "test_tokenizer",
        "global_step": 100,
        "tokens_seen": 3276800,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer_state,
        "rng_states": {},
        "best_validation_loss": 5.0,
        "history": [],
        "validation_history": [],
    }

    arguments = {
        "config_sha256": fingerprint,
        "dataset_sha256": "test_dataset",
        "tokenizer_sha256": "test_tokenizer",
        "tokens_per_step": 32768,
        "total_steps": 30518,
    }

    assert validate_checkpoint(
        state,
        **arguments,
    )

    print("PASS: Valid checkpoint compatibility")

    # Test 5: Reject incompatible checkpoints.

    for key in [
        "config_sha256",
        "dataset_sha256",
        "tokenizer_sha256",
    ]:
        invalid = {
            **arguments,
            key: "incorrect_fingerprint",
        }

        try:
            validate_checkpoint(
                state,
                **invalid,
            )
        except ValueError:
            pass
        else:
            raise AssertionError(
                f"Failed to reject mismatch: {key}"
            )

    print("PASS: Incompatible checkpoint rejection")

    # Test 6: Reject inconsistent training progress.

    invalid_state = {
        **state,
        "tokens_seen": 123,
    }

    try:
        validate_checkpoint(
            invalid_state,
            **arguments,
        )
    except ValueError:
        pass
    else:
        raise AssertionError(
            "Invalid token count was accepted"
        )

    print("PASS: Training progress validation")

    print("\nAll training-state tests passed.")


if __name__ == "__main__":
    main()
