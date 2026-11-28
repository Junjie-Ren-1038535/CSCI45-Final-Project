# Dataset Provenance and Attribution

## Pretraining dataset

OptiWeave uses FineWeb-Edu for language model
pretraining and tokenizer development.

- Repository: HuggingFaceFW/fineweb-edu
- Dataset group: sample/100BT
- Revision: 87f09149ef4734204d70ed1d046ddc9ca3f2b8f9
- Declared database license: ODC-By 1.0
- Source: https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu
- License: https://opendatacommons.org/licenses/by/1-0/
- Common Crawl terms: https://commoncrawl.org/terms-of-use

FineWeb-Edu originates from filtered web content.
Individual source documents may have separate rights
and restrictions.

## Dataset preparation

The distributed preparation pipeline performs:

- Dataset acquisition and shard discovery.
- Distributed text preprocessing.
- Byte-level BPE tokenizer training.
- Tokenization and binary shard generation.
- Training and validation partitioning.
- Dataset manifest generation.

The prepared tokenized corpus contains approximately
107.896 billion tokens.

Approximately 106.817 billion tokens belong to the
training partition and 1.079 billion to validation.

The tokenizer vocabulary contains 16,384 entries.

The final production model consumed approximately
two billion pretraining tokens, not the entire
prepared corpus.

## Instruction fine-tuning datasets

Five public datasets were combined to prepare the
supervised instruction dataset.

| Dataset | Source | Training examples retained |
|---|---|---:|
| Alpaca | https://huggingface.co/datasets/tatsu-lab/alpaca | 30,000 |
| Dolly | https://huggingface.co/datasets/databricks/databricks-dolly-15k | 10,946 |
| SQuAD | https://huggingface.co/datasets/rajpurkar/squad | 40,000 |
| SciQ | https://huggingface.co/datasets/allenai/sciq | 10,000 |
| OpenBookQA | https://huggingface.co/datasets/allenai/openbookqa | 4,952 |

Total prepared training examples: 95,898.

Total prepared validation examples: 3,000.

## Instruction data processing

The preparation pipeline performs:

- Dataset-specific normalization.
- Question and answer formatting.
- Optional context formatting.
- Duplicate removal.
- Training and validation separation.
- Sequence-length filtering.
- Tokenization.
- Answer-only supervision.
- Padding and attention-compatible sequence trimming.

Examples exceeding the supported sequence length
are excluded during preparation.

The training and validation manifests record dataset
statistics and reproducibility fingerprints.

Unlike the pretraining dataset, the instruction
download script does not pin repository revisions.

This limits exact reproducibility if upstream
datasets change.

## Attribution and licensing

OptiWeave acknowledges the original dataset creators:

- Hugging Face and the FineWeb contributors.
- Stanford Alpaca contributors.
- Databricks Dolly contributors.
- Stanford Question Answering Dataset contributors.
- Allen Institute for AI and SciQ contributors.
- Allen Institute for AI and OpenBookQA contributors.

The datasets remain subject to their respective
upstream licenses and terms.

Some instruction datasets carry noncommercial or
share-alike restrictions.

Dataset availability does not establish unrestricted
permission to redistribute datasets or trained weights.

Consult the original dataset cards and licensing
documents before reuse or redistribution.

## Distribution policy

The initial public OptiWeave release contains:

- Research source code.
- Experimental configurations.
- Numerical benchmark results.
- Training metrics.
- Technical documentation.
- Research visualizations.

The initial public release does not distribute:

- Raw training datasets.
- Prepared training examples.
- Tokenized dataset shards.
- Training checkpoints.
- Exported model weights.

Model weight redistribution requires a separate
review of the applicable upstream terms.
