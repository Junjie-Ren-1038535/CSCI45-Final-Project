# Reproducing OptiWeave Experiments

## Reference environment

- Linux
- Python 3.11
- Ray 2.58.0
- PyTorch 2.6.0
- CUDA 11.8
- NVIDIA RTX 3060 and GTX 1050
- Gigabit Ethernet

## Python environment

Create an isolated virtual environment:

    python3.11 -m venv .venv
    source .venv/bin/activate
    python -m pip install --upgrade pip

CPU environment:

    python -m pip install -r requirements-cpu.txt

GPU environment:

    python -m pip install -r requirements-cuda.txt

Custom CUDA experiments:

    python -m pip install -r requirements-cuda-kernels.txt

Development and visualization dependencies:

    python -m pip install -r requirements-dev.txt

## Distributed cluster

Install compatible Python, Ray, and PyTorch versions
on all participating workers.

Start a Ray head node:

    ray start --head --port=6379

Connect worker nodes using the actual head-node address:

    ray start --address=HEAD_NODE_IP:6379

Verify available resources:

    ray status

GPU workers require compatible NVIDIA drivers.

## Testing

Run the standalone test suites from the repository root.

    python -m tests.run_all --suite unit

Additional suites:

    python -m tests.run_all --suite dataset
    python -m tests.run_all --suite cluster
    python -m tests.run_all --suite gpu
    python -m tests.run_all --suite benchmark

Dataset tests require prepared instruction data.

Cluster and GPU tests require the corresponding
distributed infrastructure.

Cross-language tests require Julia, the benchmark
dependencies, and generated numerical validation files.

## Experiment configurations

The configs/llm directory contains the historical
training and benchmark configurations.

These configurations preserve the original experimental
settings, including reference dataset locations.

Users reproducing experiments on another system should
copy the appropriate configuration and update paths and
hardware allocations in the copy.

Changing configuration values changes the corresponding
configuration fingerprint.

## Production pretraining

After preparing the tokenizer and tokenized dataset,
the first production stage can be launched using:

    python -m optiweave.llm.train_resumable \
        --config configs/llm/production_1b.json \
        --run-name production_1b

The second production stage requires a compatible
checkpoint from the first stage and continuation-state
preparation.

Inspect the continuation command:

    python -m optiweave.llm.continuation --help

Historical training configurations and measured results
are retained for experimental comparison.

## Instruction fine-tuning

After preparing the instruction dataset and exporting
a compatible pretrained checkpoint:

    python -m optiweave.llm.sft.train \
        --config configs/llm/sft/production_2b.json \
        --run-name instruction_sft_2b

## Inference playground

Configure the model and tokenizer locations:

    export OPTIWEAVE_MODEL_PATH=/path/to/best.pt
    export OPTIWEAVE_TOKENIZER_PATH=/path/to/tokenizer.json
    export OPTIWEAVE_DEVICE=cpu
    export OPTIWEAVE_THREADS=4

Launch the inference service:

    python -m uvicorn optiweave.playground.server:app \
        --host 127.0.0.1 \
        --port 8000

Open http://localhost:8000.

## Reproducing research figures

The figures can be regenerated without retraining
the language model.

    python scripts/generate_research_figures.py

The script reads the saved experimental JSON reports
and writes PNG and SVG figures to docs/figures.

## Reproducibility limitations

Performance depends on hardware, numerical libraries,
GPU drivers, network conditions, and workload settings.

The original results should be treated as reference
measurements rather than guaranteed performance targets.

Training datasets and model checkpoints are not included
in the source repository.

Exact end-to-end reproduction requires access to the
corresponding datasets and preparation procedures.

## Optional environment configuration

The following environment variables support custom
installation locations and distributed environments.

| Variable | Purpose |
|---|---|
| OPTIWEAVE_CUDA_LIBRARY_PATH | Override CUDA library search paths |
| OPTIWEAVE_INSTRUCTION_ROOT | Instruction dataset download location |
| OPTIWEAVE_RTX3060_NODE | Ray node address for legacy RTX 3060 benchmarks |
| OPTIWEAVE_GTX1050_NODE | Ray node address for legacy GTX 1050 benchmarks |
| OPTIWEAVE_NCCL_INTERFACE | Optional NCCL network interface selection |
| OPTIWEAVE_MODEL_PATH | Inference checkpoint location |
| OPTIWEAVE_TOKENIZER_PATH | Tokenizer location |
| OPTIWEAVE_DEVICE | Inference execution device |
| OPTIWEAVE_THREADS | CPU inference thread count |

GPU library discovery assumes compatible Python environment
locations across distributed workers unless explicitly
overridden.

The instruction downloader supports a configurable root.
Other dataset preparation and training components may
require corresponding path configuration.

Historical experiment configurations retain their original
settings to preserve recorded experiment fingerprints.
