
import shutil
import uuid
from pathlib import Path

import ray
import torch

from optiweave.llm.checkpoint_coordinator import (
    DEFAULT_CHECKPOINT_DIR,
    create_checkpoint_coordinator,
    serialize_checkpoint,
    deserialize_checkpoint,
    find_head_node,
)


def main():
    ray.init(
        address="auto",
        logging_level="ERROR",
    )

    test_dir = (
        Path(DEFAULT_CHECKPOINT_DIR)
        / f"_test_{uuid.uuid4().hex}"
    )

    coordinator = None

    try:
        coordinator = create_checkpoint_coordinator(
            str(test_dir)
        )

        # Test 1: Head-node placement.

        status = ray.get(
            coordinator.status.remote()
        )

        print("Coordinator status:", status)

        assert status["node_id"] == find_head_node()

        print("PASS: Head-node placement")

        # Test 2: Initial checkpoint.

        state1 = {
            "global_step": 100,
            "tokens_seen": 3276800,
            "model": {
                "weight": torch.arange(10)
            },
        }

        payload1 = serialize_checkpoint(state1)

        result = ray.get(
            coordinator.save_latest.remote(
                payload1
            )
        )

        print("First checkpoint:", result)

        recovered = ray.get(
            coordinator.load_recovery.remote()
        )

        loaded = deserialize_checkpoint(
            recovered["payload"]
        )

        assert recovered["source"] == "latest"
        assert loaded["global_step"] == 100

        assert torch.equal(
            loaded["model"]["weight"],
            state1["model"]["weight"],
        )

        print("PASS: Initial checkpoint")

        # Test 3: Latest/previous rotation.

        state2 = {
            "global_step": 200,
            "tokens_seen": 6553600,
            "model": {
                "weight": torch.arange(10) * 2
            },
        }

        payload2 = serialize_checkpoint(state2)

        ray.get(
            coordinator.save_latest.remote(
                payload2
            )
        )

        latest = deserialize_checkpoint(
            ray.get(
                coordinator.load_named.remote(
                    "latest"
                )
            )
        )

        previous = deserialize_checkpoint(
            ray.get(
                coordinator.load_named.remote(
                    "previous"
                )
            )
        )

        assert latest["global_step"] == 200
        assert previous["global_step"] == 100

        print("PASS: Latest/previous rotation")

        # Test 4: Best and milestone checkpoints.

        ray.get(
            coordinator.save_named.remote(
                "best",
                payload2,
            )
        )

        ray.get(
            coordinator.save_named.remote(
                "milestone_200",
                payload2,
            )
        )

        checkpoints = ray.get(
            coordinator.list_checkpoints.remote()
        )

        names = {
            item["name"]
            for item in checkpoints
        }

        assert names == {
            "latest",
            "previous",
            "best",
            "milestone_200",
        }

        print("PASS: Named checkpoints")

        # Test 5: Simulated corruption.

        latest_path = test_dir / "latest.pt"

        with latest_path.open("r+b") as file:
            file.seek(-1, 2)
            original = file.read(1)
            file.seek(-1, 2)
            file.write(
                bytes([original[0] ^ 0xFF])
            )

        recovered = ray.get(
            coordinator.load_recovery.remote()
        )

        loaded = deserialize_checkpoint(
            recovered["payload"]
        )

        assert recovered["source"] == "previous"
        assert loaded["global_step"] == 100

        print("PASS: Corruption detection and fallback")

        # Test 6: Save after corruption.

        ray.get(
            coordinator.save_latest.remote(
                payload2
            )
        )

        recovered = ray.get(
            coordinator.load_recovery.remote()
        )

        loaded = deserialize_checkpoint(
            recovered["payload"]
        )

        assert recovered["source"] == "latest"
        assert loaded["global_step"] == 200

        previous = deserialize_checkpoint(
            ray.get(
                coordinator.load_named.remote(
                    "previous"
                )
            )
        )

        assert previous["global_step"] == 100

        print("PASS: Save after corruption")

        print("\nAll checkpoint coordinator tests passed.")

    finally:
        if coordinator is not None:
            ray.kill(
                coordinator,
                no_restart=True,
            )

        if test_dir.exists():
            shutil.rmtree(test_dir)

        ray.shutdown()


if __name__ == "__main__":
    main()
