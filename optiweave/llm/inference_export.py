
import io
import math

import torch


INFERENCE_FORMAT_VERSION = 1


def build_inference_state(
    checkpoint_state,
    config,
):
    history = checkpoint_state["history"]

    validation_history = checkpoint_state[
        "validation_history"
    ]

    latest_validation = (
        validation_history[-1]
        if validation_history
        else {}
    )

    best_loss = checkpoint_state[
        "best_validation_loss"
    ]

    global_step = checkpoint_state["global_step"]

    total_steps = config["training"]["max_steps"]

    summary = {
        "experiment": config["experiment"],
        "global_step": global_step,
        "total_steps": total_steps,
        "tokens_seen": checkpoint_state[
            "tokens_seen"
        ],
        "progress_percent": (
            100 * global_step / total_steps
        ),
        "training_loss": (
            history[-1]["loss"]
            if history
            else None
        ),
        "validation_loss": latest_validation.get(
            "validation_loss"
        ),
        "perplexity": latest_validation.get(
            "perplexity"
        ),
        "best_validation_loss": (
            best_loss
            if math.isfinite(best_loss)
            else None
        ),
        "config_sha256": checkpoint_state[
            "config_sha256"
        ],
        "dataset_sha256": checkpoint_state[
            "dataset_sha256"
        ],
        "tokenizer_sha256": checkpoint_state[
            "tokenizer_sha256"
        ],
    }

    return {
        "format_version": INFERENCE_FORMAT_VERSION,
        "artifact_type": "optiweave_inference",
        "model_config": dict(config["model"]),
        "model_state_dict": {
            name: tensor.detach().cpu()
            for name, tensor in checkpoint_state[
                "model_state_dict"
            ].items()
        },
        "summary": summary,
    }


def serialize_inference(state):
    buffer = io.BytesIO()

    torch.save(state, buffer)

    return buffer.getvalue()


def deserialize_inference(payload):
    return torch.load(
        io.BytesIO(payload),
        map_location="cpu",
        weights_only=True,
    )
