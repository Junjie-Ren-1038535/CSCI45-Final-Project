
import argparse
import hashlib
import time

from pathlib import Path

import torch

from tokenizers import Tokenizer

from .model import GPT
from .model_config import ModelConfig
from .generation import generate


DEFAULT_TOKENIZER = (
    "/mnt/optiweave-data/tokenizer/tokenizer.json"
)

EXPECTED_TOKENIZER_HASH = (
    "3c834c8cf967015360175f065b1955526b"
    "7ad75d8c76b199292311c34ee628f6"
)


class TextGenerator:

    def __init__(
        self,
        checkpoint_path,
        tokenizer_path=DEFAULT_TOKENIZER,
        device="auto"
    ):

        if device == "auto":
            device = (
                "cuda"
                if torch.cuda.is_available()
                else "cpu"
            )

        self.device = torch.device(device)

        tokenizer_path = Path(tokenizer_path)

        self.tokenizer_hash = hashlib.sha256(
            tokenizer_path.read_bytes()
        ).hexdigest()

        if self.tokenizer_hash != EXPECTED_TOKENIZER_HASH:
            raise ValueError(
                "Tokenizer hash mismatch"
            )

        self.tokenizer = Tokenizer.from_file(
            str(tokenizer_path)
        )

        self.checkpoint_path = Path(
            checkpoint_path
        )

        checkpoint = torch.load(
            self.checkpoint_path,
            map_location="cpu",
            weights_only=True
        )

        self.config = ModelConfig(
            **checkpoint["model_config"]
        )

        if (
            self.tokenizer.get_vocab_size()
            != self.config.vocab_size
        ):
            raise ValueError(
                "Tokenizer vocabulary mismatch"
            )

        self.model = GPT(self.config)

        self.model.load_state_dict(
            checkpoint["model_state_dict"]
        )

        self.model.to(self.device)
        self.model.eval()

        self.summary = checkpoint.get(
            "summary", {}
        )

        self.eos_id = self.tokenizer.token_to_id(
            "<eos>"
        )

    def complete(
        self,
        prompt,
        max_new_tokens=128,
        temperature=0.8,
        top_k=50,
        top_p=0.95,
        seed=42,
        add_bos=False,
        repetition_penalty=1.0,
        no_repeat_ngram_size=0,
    ):

        if not prompt.strip():
            raise ValueError("Prompt cannot be empty")

        input_ids = self.tokenizer.encode(
            prompt,
            add_special_tokens=False
        ).ids

        if add_bos:
            bos_id = self.tokenizer.token_to_id("<bos>")

            if bos_id is None:
                raise ValueError("Tokenizer has no BOS token")

            input_ids = [bos_id] + input_ids


        if not input_ids:
            raise ValueError("No input tokens")

        x = torch.tensor(
            [input_ids],
            dtype=torch.long,
            device=self.device
        )

        if self.device.type == "cuda":
            torch.cuda.synchronize()

        start = time.perf_counter()

        output = generate(
            model=self.model,
            input_ids=x,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_k=top_k,
            top_p=top_p,
            eos_id=self.eos_id,
            seed=seed,
            repetition_penalty=repetition_penalty,
            no_repeat_ngram_size=no_repeat_ngram_size,
        )

        if self.device.type == "cuda":
            torch.cuda.synchronize()

        elapsed = time.perf_counter() - start

        output_ids = output[0].tolist()

        new_ids = output_ids[len(input_ids):]

        full_text = self.tokenizer.decode(
            output_ids,
            skip_special_tokens=True
        )

        completion = self.tokenizer.decode(
            new_ids,
            skip_special_tokens=True
        )

        return {
            "prompt": prompt,
            "completion": completion,
            "full_text": full_text,
            "input_tokens": len(input_ids),
            "generated_tokens": len(new_ids),
            "generation_seconds": elapsed,
            "tokens_per_second": (
                len(new_ids) / max(elapsed, 1e-9)
            ),
            "stopped_on_eos": (
                bool(new_ids)
                and new_ids[-1] == self.eos_id
            ),
            "device": str(self.device)
        }

    def print_info(self):

        print("\nOptiWeave Language Model")
        print("=" * 65)

        print("Checkpoint:", self.checkpoint_path)
        print("Device:", self.device)
        print("Parameters:", self.model.num_parameters())
        print("Vocabulary:", self.config.vocab_size)
        print("Context:", self.config.block_size)

        print(
            "Measured training tokens:",
            self.summary.get("total_tokens", "Unknown")
        )

        print(
            "Validation loss:",
            self.summary.get(
                "final_validation_loss", "Unknown"
            )
        )

        print("=" * 65)


def print_result(result):

    print("\nGenerated text:")
    print("-" * 65)
    print(result["full_text"])
    print("-" * 65)

    print("Input tokens:", result["input_tokens"])
    print("Generated tokens:", result["generated_tokens"])

    print(
        "Generation time:",
        f"{result['generation_seconds']:.3f}s"
    )

    print(
        "Inference throughput:",
        f"{result['tokens_per_second']:.2f} tokens/s"
    )

    print("Stopped on EOS:", result["stopped_on_eos"])


def main():

    parser = argparse.ArgumentParser(
        description="OptiWeave text generation"
    )

    parser.add_argument(
        "--checkpoint",
        default="results/llm/final_auto_1024/model.pt"
    )

    parser.add_argument(
        "--tokenizer",
        default=DEFAULT_TOKENIZER
    )

    parser.add_argument("--prompt", type=str)

    parser.add_argument(
        "--max-new-tokens",
        type=int,
        default=128
    )

    parser.add_argument(
        "--temperature",
        type=float,
        default=0.8
    )

    parser.add_argument(
        "--top-k",
        type=int,
        default=50
    )

    parser.add_argument(
        "--top-p",
        type=float,
        default=0.95
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=42
    )

    parser.add_argument(
        "--device",
        default="auto"
    )

    parser.add_argument(
        "--threads",
        type=int,
        default=4
    )

    args = parser.parse_args()

    torch.set_num_threads(args.threads)

    generator = TextGenerator(
        checkpoint_path=args.checkpoint,
        tokenizer_path=args.tokenizer,
        device=args.device
    )

    generator.print_info()

    def run(prompt):

        result = generator.complete(
            prompt=prompt,
            max_new_tokens=args.max_new_tokens,
            temperature=args.temperature,
            top_k=args.top_k,
            top_p=args.top_p,
            seed=args.seed
        )

        print_result(result)

    if args.prompt is not None:

        run(args.prompt)

    else:

        print("\nInteractive text completion")
        print("Type /exit to quit.\n")

        while True:

            try:
                prompt = input("Prompt > ")
            except (EOFError, KeyboardInterrupt):
                break

            if prompt.strip().lower() in {
                "/exit", "/quit"
            }:
                break

            if prompt.strip():
                run(prompt)


if __name__ == "__main__":
    main()
