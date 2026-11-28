
import json
from pathlib import Path

import torch

from optiweave.llm.generate_text import TextGenerator
from optiweave.llm.sft.formatting import format_prompt


ROOT = Path(
    "/mnt/optiweave-data/checkpoints/llm"
)

MODELS = {
    "pretrained": ROOT / "production_1b/inference/best.pt",
    "instruction_sft": ROOT / "instruction_sft/inference/best.pt",
}

QUESTIONS = [
    "What is science?",
    "What is ReLU?",
    "What is the universe?",
    "What is machine learning?",
    "What is the difference between RAM and storage?",
    "What is gravity?",
    "What is a neural network?",
    "What is Python?",
    "What is the purpose of an operating system?",
    "Why is the sky blue?",
]


def main():

    torch.set_num_threads(4)

    results = {}

    for name, checkpoint in MODELS.items():

        generator = TextGenerator(
            checkpoint_path=checkpoint,
            device="cpu",
        )

        results[name] = []

        print("\n" + "=" * 70)
        print(name.upper())
        print("=" * 70)

        for question in QUESTIONS:

            prompt = format_prompt(question)

            result = generator.complete(
                prompt=prompt,
                max_new_tokens=100,
                temperature=0.5,
                top_k=30,
                top_p=0.9,
                seed=42,
                add_bos=True,
            )

            answer = result["completion"].strip()

            results[name].append({
                "question": question,
                "answer": answer,
                "generated_tokens": result["generated_tokens"],
                "tokens_per_second": result["tokens_per_second"],
                "stopped_on_eos": result["stopped_on_eos"],
            })

            print(f"\nQuestion: {question}")
            print(f"Answer: {answer}")

        del generator

    output = Path(
        "results/llm/sft/qa_comparison.json"
    )

    output.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    output.write_text(
        json.dumps(results, indent=2)
    )

    print(f"\nResults saved to: {output}")


if __name__ == "__main__":
    main()
