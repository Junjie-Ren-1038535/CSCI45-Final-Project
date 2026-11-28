
from dataclasses import dataclass


@dataclass
class ModelConfig:
    vocab_size: int = 16384

    block_size: int = 256
    n_layer: int = 6
    n_head: int = 8
    n_embd: int = 256

    dropout: float = 0.1
    bias: bool = False

    def __post_init__(self):
        if self.vocab_size <= 0:
            raise ValueError("Invalid vocabulary size")

        if self.n_embd % self.n_head != 0:
            raise ValueError(
                "Embedding dimension must be divisible "
                "by the number of attention heads"
            )


@dataclass
class TrainingConfig:
    micro_batch_size: int = 4
    global_batch_size: int = 32

    max_steps: int = 500

    learning_rate: float = 3e-4
    weight_decay: float = 0.1

    beta1: float = 0.9
    beta2: float = 0.95

    grad_clip: float = 1.0

    eval_interval: int = 100
    eval_steps: int = 20
    log_interval: int = 10

    seed: int = 42
    precision: str = "fp32"
