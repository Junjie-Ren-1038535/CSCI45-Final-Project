
# OptiWeave GPT — Model Card

## Model description

OptiWeave GPT is an experimental compact language model
trained from scratch using the OptiWeave distributed
machine learning framework.

The model demonstrates distributed pretraining,
checkpoint continuation, supervised instruction
fine-tuning, and interactive inference.

## Architecture

| Property | Value |
|---|---:|
| Architecture | Decoder-only transformer |
| Parameters | 8,981,760 |
| Transformer layers | 6 |
| Attention heads | 8 |
| Embedding dimension | 256 |
| Context length | 256 |
| Vocabulary size | 16,384 |
| Tokenizer | Byte-level BPE |

## Model variants

- Base model after approximately one billion tokens.
- Base model after approximately two billion tokens.
- Instruction-tuned one-billion-token model.
- Instruction-tuned two-billion-token model.

The final instruction-tuned two-billion-token model
is used by the interactive playground.

## Training

Pretraining was performed using an RTX 3060 and GTX 1050
with heterogeneous batch allocation, gradient accumulation,
and FP16 gradient communication.

The final pretraining stage processed a cumulative
2,000,027,648 tokens.

Instruction fine-tuning used 95,898 training examples
and 3,000 validation examples.

Training was performed for three epochs with answer-only
loss masking and dynamic sequence trimming.

## Evaluation

The selected model achieved:

- Instruction validation loss: 2.9049.
- Instruction validation perplexity: 18.26.
- Median CPU inference throughput: 171.53 tokens/sec.
- Median generation latency: approximately 145 ms.

The inference evaluation consisted of 19 questions
using a fixed decoding configuration.

These measurements are specific to the reference
evaluation environment.

## Intended use

- Distributed machine learning research.
- Educational demonstrations.
- Training pipeline validation.
- Experimental language model inference.
- Hardware and software optimization studies.

## Out-of-scope use

The model is not intended for:

- Medical, legal, or financial decision-making.
- Safety-critical applications.
- Reliable factual information retrieval.
- Production customer support.
- Autonomous decision-making.

## Known limitations

The model has limited factual knowledge, reasoning
capability, and context comprehension.

It can produce inaccurate, repetitive, incomplete,
or irrelevant answers.

Providing context does not guarantee that the model
will correctly extract or use the supplied information.

The 256-token context window restricts the amount
of information available during generation.

## Distribution

Training datasets and model checkpoints are not included
in the public source repository.

Any future distribution of trained weights must account
for the applicable training dataset licenses and
distribution requirements.
