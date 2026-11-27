
import hashlib
import json
import random
import re

from collections import Counter
from pathlib import Path

import numpy as np

from datasets import load_from_disk
from tokenizers import Tokenizer

from .formatting import (
    format_prompt,
    normalize_text,
)


ROOT = Path(
    "/mnt/optiweave-data/instruction"
)

RAW_DIR = ROOT / "raw"
OUTPUT_DIR = ROOT / "processed"

TOKENIZER_PATH = Path(
    "/mnt/optiweave-data/tokenizer/tokenizer.json"
)

BASELINE_PATH = Path(
    "results/llm/sft/baseline_qa.json"
)

BLOCK_SIZE = 256
SEED = 42

PAD_ID = 0
BOS_ID = 2
EOS_ID = 3
IGNORE_INDEX = -100

TARGETS = {
    "alpaca": 30000,
    "dolly": 15000,
    "squad": 40000,
    "sciq": 10000,
    "openbookqa": 5000,
}

VALIDATION_TARGETS = {
    "alpaca": 500,
    "dolly": 500,
    "squad": 1000,
    "sciq": 500,
    "openbookqa": 500,
}


def normalize_example(source, row):

    question = ""
    context = ""
    answer = ""

    if source == "alpaca":

        question = row["instruction"]
        context = row["input"]
        answer = row["output"]

    elif source == "dolly":

        question = row["instruction"]
        context = row["context"]
        answer = row["response"]

    elif source == "squad":

        question = row["question"]
        context = row["context"]

        answers = row["answers"]["text"]

        if answers:
            answer = answers[0]

    elif source == "sciq":

        question = row["question"]
        answer = row["correct_answer"]

    elif source == "openbookqa":

        question = row["question_stem"]

        choices = dict(zip(
            row["choices"]["label"],
            row["choices"]["text"],
        ))

        answer = choices.get(
            row["answerKey"], ""
        )

        options = "\n".join(
            f"{key}. {value}"
            for key, value in choices.items()
        )

        question = (
            f"{question}\n"
            f"{options}"
        )

    else:

        raise ValueError(
            f"Unknown dataset: {source}"
        )

    return {
        "source": source,
        "question": normalize_text(question),
        "context": normalize_text(context),
        "answer": normalize_text(answer),
    }


def canonical_text(text):

    return re.sub(
        r"\W+",
        " ",
        text.casefold(),
    ).strip()


def question_key(example):

    return canonical_text(
        example["question"]
    )


def example_key(example):

    text = "\n".join([
        canonical_text(example["context"]),
        canonical_text(example["question"]),
        canonical_text(example["answer"]),
    ])

    return hashlib.sha256(
        text.encode("utf-8")
    ).hexdigest()


def load_reserved_questions():

    baseline = json.loads(
        BASELINE_PATH.read_text()
    )

    return {
        canonical_text(row["question"])
        for row in baseline
    }


def encode_example(example, tokenizer):

    question = example["question"]
    context = example["context"]
    answer = example["answer"]

    if not question or not answer:
        return None, "empty"

    if (
        canonical_text(question)
        == canonical_text(answer)
    ):
        return None, "repeated_question"

    prompt = format_prompt(
        question,
        context,
    )

    prompt_ids = [BOS_ID] + tokenizer.encode(
        prompt,
        add_special_tokens=False,
    ).ids

    answer_ids = tokenizer.encode(
        " " + answer,
        add_special_tokens=False,
    ).ids + [EOS_ID]

    if len(answer_ids) < 2:
        return None, "empty_answer"

    sequence = prompt_ids + answer_ids

    # One extra token is needed for shifted labels.
    if len(sequence) > BLOCK_SIZE + 1:
        return None, "too_long"

    input_ids = sequence[:-1]
    labels = sequence[1:]

    # The final prompt token predicts the first
    # answer token and must remain supervised.
    ignored = len(prompt_ids) - 1

    labels[:ignored] = (
        [IGNORE_INDEX] * ignored
    )

    padding = BLOCK_SIZE - len(input_ids)

    input_ids += [PAD_ID] * padding
    labels += [IGNORE_INDEX] * padding

    return {
        "input_ids": np.asarray(
            input_ids,
            dtype=np.uint16,
        ),
        "labels": np.asarray(
            labels,
            dtype=np.int16,
        ),
        "sequence_tokens": len(sequence) - 1,
        "supervised_tokens": len(answer_ids),
    }, None


def collect_examples(
    dataset,
    source,
    target,
    tokenizer,
    reserved,
    blocked_questions,
    seen_examples,
    statistics,
):

    examples = []
    encoded = []

    for row in dataset:

        example = normalize_example(
            source,
            row,
        )

        qkey = question_key(example)

        if qkey in reserved:
            statistics["reserved"] += 1
            continue

        if qkey in blocked_questions:
            statistics["split_overlap"] += 1
            continue

        key = example_key(example)

        if key in seen_examples:
            statistics["duplicate"] += 1
            continue

        tokens, reason = encode_example(
            example,
            tokenizer,
        )

        if tokens is None:
            statistics[reason] += 1
            continue

        seen_examples.add(key)

        examples.append(example)
        encoded.append(tokens)

        statistics["accepted"] += 1

        if len(examples) >= target:
            break

    return examples, encoded


def save_split(name, examples, encoded):

    if not encoded:
        raise RuntimeError(
            f"Empty split: {name}"
        )

    jsonl_path = OUTPUT_DIR / f"{name}.jsonl"

    with jsonl_path.open(
        "w", encoding="utf-8"
    ) as file:

        for example in examples:

            file.write(
                json.dumps(
                    example,
                    ensure_ascii=False,
                ) + "\n"
            )

    inputs = np.stack([
        row["input_ids"]
        for row in encoded
    ])

    labels = np.stack([
        row["labels"]
        for row in encoded
    ])

    npz_path = OUTPUT_DIR / f"{name}.npz"

    np.savez_compressed(
        npz_path,
        input_ids=inputs,
        labels=labels,
    )

    return {
        "examples": len(examples),
        "shape": list(inputs.shape),
        "sequence_tokens": sum(
            row["sequence_tokens"]
            for row in encoded
        ),
        "supervised_tokens": int(
            np.count_nonzero(
                labels != IGNORE_INDEX
            )
        ),
        "padded_positions": int(inputs.size),
        "sources": dict(Counter(
            row["source"]
            for row in examples
        )),
        "sha256": hashlib.sha256(
            npz_path.read_bytes()
        ).hexdigest(),
    }


def main():

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    tokenizer = Tokenizer.from_file(
        str(TOKENIZER_PATH)
    )

    assert tokenizer.get_vocab_size() == 16384

    assert tokenizer.token_to_id("<pad>") == PAD_ID
    assert tokenizer.token_to_id("<bos>") == BOS_ID
    assert tokenizer.token_to_id("<eos>") == EOS_ID

    reserved = load_reserved_questions()

    train_examples = []
    train_encoded = []

    validation_examples = []
    validation_encoded = []

    seen_examples = set()
    validation_questions = set()

    statistics = {}

    datasets = {}
    splits = {}

    for source in TARGETS:

        datasets[source] = load_from_disk(
            str(RAW_DIR / source)
        )

        dataset = datasets[source]

        if "validation" in dataset:

            splits[source] = {
                "train": dataset["train"].shuffle(
                    seed=SEED
                ),
                "validation": dataset[
                    "validation"
                ].shuffle(seed=SEED),
            }

        else:

            split = dataset[
                "train"
            ].train_test_split(
                test_size=0.05,
                seed=SEED,
            )

            splits[source] = {
                "train": split["train"],
                "validation": split["test"],
            }

        statistics[source] = {
            "train": Counter(),
            "validation": Counter(),
        }

    # Process validation first so that training
    # cannot include its questions or examples.
    for source in TARGETS:

        examples, encoded = collect_examples(
            dataset=splits[source]["validation"],
            source=source,
            target=VALIDATION_TARGETS[source],
            tokenizer=tokenizer,
            reserved=reserved,
            blocked_questions=set(),
            seen_examples=seen_examples,
            statistics=statistics[source]["validation"],
        )

        validation_examples.extend(examples)
        validation_encoded.extend(encoded)

        validation_questions.update(
            question_key(row)
            for row in examples
        )

    for source in TARGETS:

        examples, encoded = collect_examples(
            dataset=splits[source]["train"],
            source=source,
            target=TARGETS[source],
            tokenizer=tokenizer,
            reserved=reserved,
            blocked_questions=validation_questions,
            seen_examples=seen_examples,
            statistics=statistics[source]["train"],
        )

        train_examples.extend(examples)
        train_encoded.extend(encoded)

        print(
            f"{source:15s}"
            f"train={len(examples):>7,}"
        )

    # Deterministic mixing across sources.
    rng = random.Random(SEED)

    pairs = list(zip(
        train_examples,
        train_encoded,
    ))

    rng.shuffle(pairs)

    train_examples, train_encoded = map(
        list,
        zip(*pairs),
    )

    manifest = {
        "format_version": 1,
        "seed": SEED,
        "block_size": BLOCK_SIZE,
        "vocab_size": tokenizer.get_vocab_size(),
        "pad_id": PAD_ID,
        "bos_id": BOS_ID,
        "eos_id": EOS_ID,
        "ignore_index": IGNORE_INDEX,
        "tokenizer_sha256": hashlib.sha256(
            TOKENIZER_PATH.read_bytes()
        ).hexdigest(),
        "train": save_split(
            "train",
            train_examples,
            train_encoded,
        ),
        "validation": save_split(
            "validation",
            validation_examples,
            validation_encoded,
        ),
        "filter_statistics": statistics,
    }

    manifest_path = OUTPUT_DIR / "manifest.json"

    manifest_path.write_text(
        json.dumps(
            manifest,
            indent=2,
        )
    )

    print("\nPREPROCESSING COMPLETE")
    print(json.dumps(
        manifest,
        indent=2,
    ))


if __name__ == "__main__":
    main()
