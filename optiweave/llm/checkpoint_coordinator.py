
import hashlib
import io
import os
import re
import socket
import tempfile
from pathlib import Path

import ray
import torch

from ray.util.scheduling_strategies import (
    NodeAffinitySchedulingStrategy,
)


DEFAULT_CHECKPOINT_DIR = (
    "/mnt/optiweave-data/checkpoints/llm"
)


def find_head_node():
    nodes = [
        node
        for node in ray.nodes()
        if node["Alive"]
        and "node:__internal_head__" in node["Resources"]
    ]

    if len(nodes) != 1:
        raise RuntimeError(
            f"Expected one active head node, found {len(nodes)}"
        )

    return nodes[0]["NodeID"]


def serialize_checkpoint(state):
    buffer = io.BytesIO()
    torch.save(state, buffer)
    return buffer.getvalue()


def deserialize_checkpoint(payload):
    return torch.load(
        io.BytesIO(payload),
        map_location="cpu",
        weights_only=False,
    )


@ray.remote(num_cpus=1, max_restarts=0)
class CheckpointCoordinator:

    def __init__(self, checkpoint_dir):
        self.root = Path(checkpoint_dir)
        self.root.mkdir(parents=True, exist_ok=True)

    def _path(self, name):
        if not re.fullmatch(r"[A-Za-z0-9_-]+", name):
            raise ValueError(
                f"Invalid checkpoint name: {name}"
            )

        return self.root / f"{name}.pt"

    def _atomic_write(self, path, data):
        fd, temporary = tempfile.mkstemp(
            prefix=f".{path.name}.",
            suffix=".tmp",
            dir=path.parent,
        )

        try:
            with os.fdopen(fd, "wb") as file:
                file.write(data)
                file.flush()
                os.fsync(file.fileno())

            os.replace(temporary, path)

            directory_fd = os.open(
                path.parent,
                os.O_RDONLY | os.O_DIRECTORY,
            )

            try:
                os.fsync(directory_fd)
            finally:
                os.close(directory_fd)

        finally:
            if os.path.exists(temporary):
                os.unlink(temporary)

    def _pack(self, payload):
        checksum = hashlib.sha256(payload).digest()
        return b"OWCKPT01" + checksum + payload

    def _unpack(self, data):
        if len(data) < 40 or data[:8] != b"OWCKPT01":
            raise ValueError(
                "Invalid checkpoint header"
            )

        expected = data[8:40]
        payload = data[40:]
        actual = hashlib.sha256(payload).digest()

        if actual != expected:
            raise ValueError(
                "Checkpoint checksum mismatch"
            )

        return payload

    def save_latest(self, payload):
        latest = self._path("latest")
        previous = self._path("previous")

        if latest.exists():
            existing = latest.read_bytes()

            try:
                self._unpack(existing)
            except ValueError:
                # Preserve the previous valid checkpoint.
                pass
            else:
                self._atomic_write(
                    previous,
                    existing,
                )

        self._atomic_write(
            latest,
            self._pack(payload),
        )

        return {
            "path": str(latest),
            "bytes": len(payload),
            "sha256": hashlib.sha256(
                payload
            ).hexdigest(),
        }

    def save_named(self, name, payload):
        if name in {"latest", "previous"}:
            raise ValueError(
                "Use save_latest for recovery checkpoints"
            )

        path = self._path(name)

        self._atomic_write(
            path,
            self._pack(payload),
        )

        return {
            "path": str(path),
            "bytes": len(payload),
            "sha256": hashlib.sha256(
                payload
            ).hexdigest(),
        }


    def save_inference(self, name, payload):
        if not re.fullmatch(
            r"[A-Za-z0-9_-]+",
            name,
        ):
            raise ValueError(
                f"Invalid inference name: {name}"
            )

        inference_dir = self.root / "inference"

        inference_dir.mkdir(
            parents=True,
            exist_ok=True,
        )

        path = inference_dir / f"{name}.pt"

        self._atomic_write(path, payload)

        return {
            "path": str(path),
            "bytes": len(payload),
            "sha256": hashlib.sha256(
                payload
            ).hexdigest(),
        }


    def load_named(self, name):
        path = self._path(name)

        return self._unpack(
            path.read_bytes()
        )

    def load_recovery(self):
        errors = {}

        for name in ("latest", "previous"):
            try:
                payload = self.load_named(name)

                return {
                    "source": name,
                    "payload": payload,
                }

            except (OSError, ValueError) as error:
                errors[name] = str(error)

        raise RuntimeError(
            f"No valid recovery checkpoint: {errors}"
        )

    def list_checkpoints(self):
        return [
            {
                "name": path.stem,
                "bytes": path.stat().st_size,
                "path": str(path),
            }
            for path in sorted(
                self.root.glob("*.pt")
            )
        ]

    def status(self):
        return {
            "hostname": socket.gethostname(),
            "node_id": (
                ray.get_runtime_context().get_node_id()
            ),
            "checkpoint_dir": str(self.root),
            "checkpoints": self.list_checkpoints(),
        }


def create_checkpoint_coordinator(
    checkpoint_dir=DEFAULT_CHECKPOINT_DIR,
):
    head_node_id = find_head_node()

    return CheckpointCoordinator.options(
        scheduling_strategy=(
            NodeAffinitySchedulingStrategy(
                node_id=head_node_id,
                soft=False,
            )
        ),
    ).remote(checkpoint_dir)
