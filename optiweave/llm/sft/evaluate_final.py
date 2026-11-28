
import json
import statistics
from pathlib import Path

import torch

from optiweave.llm.generate_text import TextGenerator
from optiweave.llm.sft.formatting import format_prompt
from optiweave.llm.sft.evaluate import QUESTIONS


ROOT = Path("/mnt/optiweave-data/checkpoints/llm")

MODELS = {
    "base_1b": ROOT / "production_1b/inference/best.pt",
    "base_2b": ROOT / "production_2b/inference/best.pt",
    "sft_1b": ROOT / "instruction_sft/inference/best.pt",
    "sft_2b": ROOT / "instruction_sft_2b/inference/best.pt",
}

CASES = [
    {
        "category": "general_qa",
        "question": question,
        "context": "",
        "reference": None,
    }
    for question in QUESTIONS
]

CASES += [
    {
        "category": "technical_qa",
        "question": "What does a GPU do?",
        "context": "",
        "reference": "Parallel computation",
    },
    {
        "category": "technical_qa",
        "question": "What is gradient descent?",
        "context": "",
        "reference": "Optimization using gradients",
    },
    {
        "category": "technical_qa",
        "question": "What is overfitting?",
        "context": "",
        "reference": "Poor generalization to unseen data",
    },
    {
        "category": "technical_qa",
        "question": "What is a token in a language model?",
        "context": "",
        "reference": "A unit of text",
    },
    {
        "category": "context_qa",
        "context": (
            "OptiWeave uses an RTX 3060 and a GTX 1050 "
            "for distributed training."
        ),
        "question": "Which two GPUs does OptiWeave use?",
        "reference": "RTX 3060 and GTX 1050",
    },
    {
        "category": "context_qa",
        "context": (
            "The fictional planet Velora has three moons "
            "and an average temperature of 18 degrees Celsius."
        ),
        "question": "How many moons does Velora have?",
        "reference": "Three",
    },
    {
        "category": "context_qa",
        "context": (
            "The ReLU activation function returns zero "
            "for negative inputs."
        ),
        "question": "What does ReLU return for an input of -5?",
        "reference": "Zero",
    },
    {
        "category": "context_qa",
        "context": (
            "The laboratory has 12 computers. "
            "Four computers are used for storage."
        ),
        "question": "How many computers are used for storage?",
        "reference": "Four",
    },
    {
        "category": "context_qa",
        "context": (
            "Project Orion was completed on November 15. "
            "Project Atlas was completed on November 20."
        ),
        "question": "When was Project Atlas completed?",
        "reference": "November 20",
    },
]

SETTINGS = {
    "max_new_tokens": 100,
    "temperature": 0.5,
    "top_k": 30,
    "top_p": 0.9,
    "seed": 42,
    "add_bos": True,
    "repetition_penalty": 1.2,
    "no_repeat_ngram_size": 3,
}


def repeated_trigram_fraction(text):
    words = text.lower().split()

    trigrams = [
        tuple(words[i:i + 3])
        for i in range(len(words) - 2)
    ]

    if not trigrams:
        return 0.0

    return 1.0 - len(set(trigrams)) / len(trigrams)


def main():
    torch.set_num_threads(4)

    report = {
        "settings": SETTINGS,
        "device": "cpu",
        "cpu_threads": 4,
        "models": {},
    }

    for name, checkpoint in MODELS.items():

        if not checkpoint.is_file():
            raise FileNotFoundError(checkpoint)

        generator = TextGenerator(
            checkpoint_path=checkpoint,
            device="cpu",
        )

        rows = []

        print("\n" + "=" * 70)
        print(name.upper())
        print("=" * 70)

        # Warm up inference before recording measurements.
        generator.complete(
            prompt="Question: What is science?\nAnswer:",
            **SETTINGS,
        )

        for index, case in enumerate(CASES, start=1):

            prompt = format_prompt(
                case["question"],
                case["context"],
            )

            result = generator.complete(
                prompt=prompt,
                **SETTINGS,
            )

            answer = result["completion"].strip()

            row = {
                "case_id": index,
                **case,
                "answer": answer,
                "generated_tokens": result["generated_tokens"],
                "generation_seconds": result["generation_seconds"],
                "tokens_per_second": result["tokens_per_second"],
                "stopped_on_eos": result["stopped_on_eos"],
                "repeated_trigram_fraction":
                    repeated_trigram_fraction(answer),
            }

            rows.append(row)

            print(f"\n[{index}] {case['question']}")
            print(f"Answer: {answer}")

        report["models"][name] = {
            "checkpoint_summary": generator.summary,
            "summary": {
                "questions": len(rows),
                "median_tokens_per_second": statistics.median(
                    row["tokens_per_second"] for row in rows
                ),
                "median_generation_seconds": statistics.median(
                    row["generation_seconds"] for row in rows
                ),
                "mean_repeated_trigram_fraction": statistics.mean(
                    row["repeated_trigram_fraction"] for row in rows
                ),
                "eos_rate": statistics.mean(
                    row["stopped_on_eos"] for row in rows
                ),
            },
            "results": rows,
        }

        del generator

    output = Path("results/llm/sft/final_qa_comparison.json")
    output.parent.mkdir(parents=True, exist_ok=True)

    output.write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )

    print("\nFINAL EVALUATION SUMMARY")

    for name, model in report["models"].items():
        print(name)
        print(json.dumps(model["summary"], indent=2))

    print(f"\nResults saved to {output}")


if __name__ == "__main__":
    main()
