
# OptiWeave

### Resource-Efficient Distributed Machine Learning

OptiWeave is a research-oriented distributed machine learning
framework designed to improve computational performance across
heterogeneous hardware through adaptive workload distribution,
communication optimization, and GPU acceleration.

Developed as a CSCI 45 final project, OptiWeave investigates
whether existing consumer-grade computing hardware can be
combined into an effective distributed machine learning system.

## Project objectives

- Optimize distributed computation across heterogeneous nodes.
- Allocate workloads according to measured hardware performance.
- Reduce distributed gradient communication overhead.
- Implement and evaluate custom CUDA kernels.
- Compare Python and Julia numerical computing performance.
- Train a GPT-style language model from scratch.
- Support resumable distributed training and checkpoint recovery.
- Provide an interactive language model inference playground.

## Technology stack

| Technology | Purpose |
|---|---|
| Python | Core framework and machine learning |
| Julia | Cross-language numerical benchmarks |
| CUDA | Custom GPU kernels |
| Ray | Distributed execution and resource management |
| PyTorch | Neural networks and distributed training |
| NCCL | GPU collective communication |
| NumPy | Numerical computing |
| Apache Arrow | Dataset processing |
| FastAPI | Inference API |
| HTML, CSS, JavaScript | Interactive playground |

## System architecture

```mermaid
flowchart TD
    U[User / CLI] --> H[Ray Head Node]
    H --> P[Hardware Profiling]
    P --> S[Adaptive Scheduler]
    S --> C[CPU Workers]
    S --> G1[RTX 3060 Worker]
    S --> G2[GTX 1050 Worker]

    C --> D[Distributed Data Processing]
    D --> T[Tokenized Dataset]

    T --> G1
    T --> G2

    G1 <-->|NCCL / FP16 Communication| G2

    G1 --> K[Checkpoint Coordinator]
    G2 --> K

    K --> M[Inference Model]
    M --> A[FastAPI]
    A --> W[Web Playground]
```

## Key features

### Adaptive workload scheduling

OptiWeave profiles available computing resources and distributes
workloads according to their measured performance rather than
assuming that all workers have equivalent capabilities.

### Heterogeneous GPU training

The distributed training implementation supports GPUs with
different computational capabilities and memory capacities.

The experimental system combines:

- NVIDIA GeForce RTX 3060, 12 GB VRAM
- NVIDIA GeForce GTX 1050, 4 GB VRAM

Adaptive batch allocation and FP16 gradient communication
are used to improve distributed training throughput.

### Custom CUDA kernels

The CUDA subsystem includes:

- Naive matrix multiplication
- Tiled matrix multiplication
- Fused activation kernels
- GPU benchmarking and inference experiments

### Distributed data processing

The data pipeline supports distributed preprocessing,
tokenization, dataset validation, and sharded token storage.

The prepared tokenized corpus contains approximately
107.9 billion tokens, including training and validation data.

Only a subset of this corpus was consumed during the
completed language model training runs.

### Resumable training

The training system includes:

- Checkpoint integrity verification
- Atomic checkpoint writes
- Previous-checkpoint recovery
- Optimizer state preservation
- Random number generator state preservation
- Multi-stage training continuation
- Inference checkpoint export

## Experimental results

### Distributed training optimization

| Configuration | Throughput (tokens/sec) |
|---|---:|
| RTX 3060 baseline | 74,429 |
| GTX 1050 baseline | 14,841 |
| Standard heterogeneous DDP | 13,922 |
| Adaptive heterogeneous DDP | 18,306 |
| Adaptive DDP with FP16 communication | 29,440 |

Adaptive allocation combined with FP16 communication
achieved approximately 2.11x the throughput of the
standard heterogeneous DDP configuration in this experiment.

### Large-batch training

Repeated large-batch experiments produced approximately:

| Configuration | Throughput (tokens/sec) |
|---|---:|
| Single RTX 3060 | 80,069 |
| Adaptive heterogeneous GPUs | 89,823 |

The adaptive distributed configuration achieved approximately
12.18% higher throughput in this experimental setting.

These results depend on batch size, communication overhead,
hardware characteristics, and workload configuration.

### Python and Julia comparison

The cross-language benchmark suite evaluates six numerical
operations across four matrix sizes, two floating-point
precisions, and four BLAS thread configurations.

| Metric | Result |
|---|---:|
| Paired configurations | 192 |
| Measured execution timings | 7,680 |
| Python wins | 148 |
| Julia wins | 16 |
| Similar performance | 28 |

Python achieved a geometric mean speedup of approximately
1.584x relative to Julia across the tested configurations.

These results are implementation-specific and should not
be interpreted as universal programming language rankings.

## OptiWeave GPT

A compact decoder-only transformer was trained from scratch
using the distributed optimization framework.

### Model architecture

| Property | Value |
|---|---:|
| Parameters | 8,981,760 |
| Transformer layers | 6 |
| Attention heads | 8 |
| Embedding dimension | 256 |
| Context length | 256 tokens |
| Vocabulary size | 16,384 |
| Tokenizer | Byte-level BPE |

### Pretraining results

| Metric | 1B model | 2B model |
|---|---:|---:|
| Training tokens | 1,000,013,824 | 2,000,027,648 |
| Final validation loss | 4.0084 | 3.9551 |
| Final validation perplexity | 55.06 | 52.20 |

The second training stage continued from the first model
while preserving optimizer and training state.

### Supervised instruction fine-tuning

Both pretrained checkpoints were subsequently instruction-tuned.

| Metric | 1B SFT | 2B SFT |
|---|---:|---:|
| Final validation loss | 2.9552 | 2.9049 |
| Validation perplexity | 19.21 | 18.26 |
| Training example presentations | 287,694 | 287,694 |
| Supervised tokens | 8,005,533 | 8,005,533 |

Length-aware batching and dynamic padding reduced the number
of processed token positions by approximately 51.86%
relative to fixed-length padding.

This reduction describes token-position processing, not
a measured reduction in runtime or energy consumption.

### Final inference evaluation

All four model variants were evaluated using 19 questions
per model under the same decoding settings.

| Model | Median tokens/sec | Median latency | EOS rate |
|---|---:|---:|---:|
| Base 1B | 122.97 | 813 ms | 21.05% |
| Base 2B | 128.38 | 779 ms | 42.11% |
| SFT 1B | 162.03 | 231 ms | 94.74% |
| SFT 2B | 171.53 | 145 ms | 100% |

The 2B instruction-tuned model was selected for the
interactive research playground.

The latency differences are influenced by generated response
lengths and should not be attributed solely to computational
optimization.

## Installation

Python 3.11 is the reference Python environment.

Create and activate a virtual environment:

```bash
python3.11 -m venv .venv
source .venv/bin/activate
```

For CPU execution:

```bash
python -m pip install -r requirements-cpu.txt
```

For NVIDIA GPU execution using CUDA 11.8:

```bash
python -m pip install -r requirements-cuda.txt
```

For development and numerical benchmarking:

```bash
python -m pip install -r requirements-dev.txt
```

Custom CUDA kernel experiments additionally require a
compatible CuPy installation and NVIDIA driver environment.

## Research playground

The playground provides:

- Question answering
- Optional context input
- Configurable generation parameters
- Repetition controls
- Inference performance statistics
- Light and dark themes

A compatible instruction-tuned inference checkpoint and
tokenizer are required.

Configure their locations:

```bash
export OPTIWEAVE_MODEL_PATH=/path/to/best.pt
export OPTIWEAVE_TOKENIZER_PATH=/path/to/tokenizer.json
export OPTIWEAVE_DEVICE=cpu
export OPTIWEAVE_THREADS=4
```

Start the application:

```bash
python -m uvicorn optiweave.playground.server:app \
    --host 127.0.0.1 \
    --port 8000
```

Open http://localhost:8000 in a browser.

The model weights and training datasets are not included
in this repository.

## Repository structure

```text
OptiWeave/
├── optiweave/
│   ├── cuda/
│   ├── llm/
│   │   └── sft/
│   ├── playground/
│   ├── cluster.py
│   ├── engine.py
│   ├── profiler.py
│   ├── scheduler.py
│   └── metrics.py
├── benchmarks/
├── configs/
├── results/
├── tests/
├── docs/
└── README.md
```

## Limitations

OptiWeave is an experimental research framework.

- Distributed training does not outperform single-GPU
  training under every workload configuration.
- Network communication can become a performance bottleneck.
- Larger batches may improve throughput while reducing
  convergence quality under a fixed token budget.
- Cross-language results depend on implementation details
  and numerical libraries.
- The language model has limited factual knowledge and
  context understanding.
- The question-answer evaluation is small and does not
  establish broad generalization or factual reliability.

The language model is intended to demonstrate the training
and optimization pipeline, rather than serve as a reliable
general-purpose AI assistant.

## Reproducibility

Experimental configurations and selected measured results
are maintained in the `configs/` and `results/` directories.

Hardware, operating system, numerical library versions,
network conditions, and random seeds can affect results.

## Academic project

CSCI 45 Final Project

OptiWeave explores distributed systems, programming
languages, GPU computing, numerical performance, and
machine learning through a unified experimental framework.

## Technical documentation

| Document | Description |
|---|---|
| [Architecture](docs/architecture.md) | System design and distributed execution |
| [Experimental evaluation](docs/experiments.md) | Methodology, performance results and limitations |
| [Model card](docs/model_card.md) | Model architecture, training and intended use |
| [Reproducibility guide](docs/reproduction.md) | Installation, testing and experiment reproduction |
| [Dataset provenance](docs/datasets.md) | Data sources, preparation and distribution policy |
| [FP16 optimization](docs/fp16_optimization.md) | Reduced-precision communication experiments |

## Research highlights

### Distributed GPU optimization

![Distributed training throughput](docs/figures/01_distributed_training.svg)

### Repeated heterogeneous GPU experiments

![Repeated GPU benchmarks](docs/figures/02_repeated_gpu_benchmarks.svg)

Error bars represent the standard deviation across
three trials per configuration.

### Communication optimization

![Communication latency](docs/figures/03_communication_latency.svg)

### Throughput and convergence trade-off

![Batch throughput](docs/figures/05_batch_throughput.svg)

![Batch convergence](docs/figures/06_batch_convergence.svg)

### Language model training

![Pretraining progress](docs/figures/07_pretraining_history.svg)

![Instruction fine-tuning](docs/figures/09_instruction_convergence.svg)

### Dynamic sequence trimming

![Dynamic padding](docs/figures/10_dynamic_padding.svg)

The reduction represents processed token positions,
not a directly measured runtime improvement.

Additional figures are available in
[docs/figures](docs/figures/).

## License

The original OptiWeave software is released under
the [MIT License](LICENSE).

Third-party software and datasets remain subject
to their respective licenses and terms.

The MIT License does not grant additional rights
to third-party datasets or trained model weights.

See [Dataset provenance](docs/datasets.md) for
additional information.
