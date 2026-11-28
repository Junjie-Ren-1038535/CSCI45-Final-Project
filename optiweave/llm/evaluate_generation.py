
import argparse
import json

from pathlib import Path

import torch

from .generate_text import TextGenerator


PROMPTS = {
    "general_knowledge":
        "The Earth revolves around",

    "technology":
        "Artificial intelligence is",

    "science":
        "The speed of light is",

    "programming":
        "Python is a programming language that",

    "storytelling":
        "Once upon a time, there was",

    "geography":
        "California is a state located",

    "reasoning":
        "The main difference between",

    "everyday_language":
        "One of the best ways to learn",

    "mathematics":
        "The sum of two positive numbers is",

    "education":
        "Machine learning is a field of computer science"
}


DEFAULT_EXPERIMENTS = [
    "rtx3060_baseline",
    "ddp_adaptive_fp16",
    "final_auto_1024",
    "final_auto_2048"
]


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--experiments",
        nargs="+",
        default=DEFAULT_EXPERIMENTS
    )

    parser.add_argument(
        "--max-new-tokens",
        type=int,
        default=64
    )

    parser.add_argument(
        "--device",
        default="cpu"
    )

    parser.add_argument(
        "--output",
        default=(
            "results/llm/"
            "generation_evaluation_baseline.json"
        )
    )

    args = parser.parse_args()

    torch.set_num_threads(4)

    root = Path("results/llm")

    report = {
        "settings": {
            "max_new_tokens": args.max_new_tokens,
            "temperature": 0.8,
            "top_k": 50,
            "top_p": 0.95,
            "seed": 42
        },
        "experiments": []
    }

    for experiment in args.experiments:

        checkpoint = (
            root / experiment / "model.pt"
        )

        if not checkpoint.exists():
            print("Missing:", checkpoint)
            continue

        generator = TextGenerator(
            checkpoint_path=checkpoint,
            device=args.device
        )

        generator.print_info()

        experiment_results = {
            "experiment": experiment,
            "model_parameters": (
                generator.model.num_parameters()
            ),
            "tokenizer_sha256": (
                generator.tokenizer_hash
            ),
            "training_summary": generator.summary,
            "samples": []
        }

        for category, prompt in PROMPTS.items():

            result = generator.complete(
                prompt=prompt,
                max_new_tokens=args.max_new_tokens,
                temperature=0.8,
                top_k=50,
                top_p=0.95,
                seed=42
            )

            result["category"] = category

            experiment_results["samples"].append(
                result
            )

            print(f"\n[{category}]")
            print(result["full_text"])

            print(
                f"TPS: "
                f"{result['tokens_per_second']:.2f}"
            )

        report["experiments"].append(
            experiment_results
        )

        del generator

    output = Path(args.output)

    output.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    output.write_text(
        json.dumps(
            report,
            indent=2,
            ensure_ascii=False
        ),
        encoding="utf-8"
    )

    print("\nSaved:", output)


if __name__ == "__main__":
    main()
