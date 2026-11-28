
# OptiWeave System Architecture

## 1. Overview

OptiWeave is a distributed machine learning and numerical
computing framework designed for heterogeneous computing
environments.

Its architecture combines resource discovery, hardware
profiling, adaptive scheduling, distributed data processing,
GPU acceleration, model training, and inference.

The primary design objective is to improve computational
throughput by accounting for differences in worker performance
and reducing distributed execution overhead.

## 2. Architectural layers

```mermaid
flowchart TD
    A[Application and CLI] --> B[Execution Engine]
    B --> C[Cluster Discovery]
    B --> D[Hardware Profiler]
    C --> E[Adaptive Scheduler]
    D --> E
    E --> F[CPU Backend]
    E --> G[PyTorch GPU Backend]
    E --> H[Custom CUDA Backend]
    F --> I[Ray Workers]
    G --> I
    H --> I
    I --> J[Metrics and Experimental Results]
```

### Application layer

Provides command-line interfaces, experiment configurations,
benchmark entry points, and the inference playground.

### Cluster management layer

Uses Ray to discover available computing nodes and their
CPU, GPU, and memory resources.

### Profiling layer

Measures computational performance using representative
workloads instead of relying exclusively on hardware
specifications.

### Scheduling layer

Supports single-worker, distributed, and adaptive execution.

Adaptive scheduling assigns different workload sizes to
workers according to measured computational performance.

### Execution layer

Executes numerical workloads using CPU operations,
PyTorch GPU operations, or custom CUDA kernels.

### Metrics layer

Records runtime, throughput, speedup, worker-level
performance, and scaling efficiency.

## 3. Reference hardware environment

The experimental environment consists of a heterogeneous
Ray cluster connected through Gigabit Ethernet.

The principal GPU workers are:

| GPU | VRAM | Architecture |
|---|---:|---|
| NVIDIA RTX 3060 | 12 GB | Ampere |
| NVIDIA GTX 1050 | 4 GB | Pascal |

Additional CPU workers provide distributed preprocessing
and numerical computation capabilities.

The reference software environment includes Python 3.11,
Ray 2.58.0, PyTorch 2.6.0, and CUDA 11.8.

## 4. Adaptive workload allocation

Equal workload distribution can cause faster workers to
wait for slower workers.

For independent computational tasks, a proportional
allocation can be expressed as:

$$
n_i \approx N \frac{p_i}{\sum_j p_j}
$$

where:

- N is the total workload.
- p_i is the measured performance of worker i.
- n_i is the assigned workload of worker i.

The implementation additionally accounts for integer
allocation and workload-specific constraints.

## 5. Custom CUDA subsystem

The CUDA subsystem implements and evaluates:

- Naive matrix multiplication.
- Tiled matrix multiplication.
- Fused activation operations.
- GPU workload execution.
- Numerical inference operations.

Kernel fusion reduces the need to materialize intermediate
arrays between consecutive operations.

Performance improvements depend on workload dimensions,
GPU architecture, memory access patterns, and kernel
launch overhead.

## 6. Distributed language model pipeline

```mermaid
flowchart TD
    A[Raw Text Corpus] --> B[Distributed Preprocessing]
    B --> C[Byte-Level BPE Tokenizer]
    C --> D[Tokenized Shards]
    D --> E[GPU Calibration]
    E --> F[Adaptive Batch Allocation]
    F --> G[Distributed Pretraining]
    G --> H[Checkpoint Coordinator]
    H --> I[Training Continuation]
    I --> J[Instruction Fine-Tuning]
    J --> K[Inference Export]
    K --> L[FastAPI Playground]
```

The pipeline prepares a sharded tokenized corpus and
trains a compact decoder-only transformer using
heterogeneous GPU workers.

The model contains 8,981,760 parameters, six transformer
layers, eight attention heads, and a context length of
256 tokens.

## 7. Distributed gradient optimization

Distributed training uses PyTorch DistributedDataParallel
with NCCL communication.

The optimization strategy combines:

- Unequal local batch allocation.
- Gradient accumulation.
- Reduced synchronization frequency.
- FP16 gradient communication.
- FP32 model computation.
- Correct loss weighting across unequal worker batches.

For worker i processing n_i samples in a global batch N,
the local mean loss can be scaled by:

$$
w_i = \frac{W n_i}{N}
$$

where W is the number of distributed workers.

This compensates for DDP gradient averaging when workers
process unequal numbers of samples.

Instruction fine-tuning instead uses the global count
of supervised tokens to normalize the answer-only loss.

## 8. Checkpoint architecture

The checkpoint coordinator centralizes persistent training
state management.

Checkpoint state includes:

- Model parameters.
- Optimizer state.
- Training progress.
- Random number generator state.
- Configuration fingerprints.
- Dataset fingerprints.
- Validation history.

Atomic writes and checksum verification protect against
partially written or corrupted checkpoints.

The previous valid checkpoint provides a recovery
mechanism when the latest checkpoint cannot be loaded.

Inference exports contain the model state and configuration
required for generation without the full optimizer state.

## 9. Instruction fine-tuning

The supervised fine-tuning pipeline supports:

- Instruction and question-answer formatting.
- Optional context input.
- Answer-only loss masking.
- Length-aware batch sampling.
- Dynamic sequence trimming.
- Heterogeneous GPU batch allocation.

Dynamic trimming reduces unnecessary padded token
positions during training.

## 10. Inference architecture

```mermaid
flowchart LR
    A[Browser] --> B[FastAPI]
    B --> C[Prompt Formatting]
    C --> D[Tokenizer]
    D --> E[Transformer]
    E --> F[Decoding Controls]
    F --> G[Generated Answer]
    G --> B
    B --> A
```

The inference service exposes model information, health
status, and text generation endpoints.

The playground uses the selected instruction-tuned model
and reports generation throughput, latency, token count,
and termination reason.

## 11. Design trade-offs

Distributed execution introduces communication,
synchronization, and scheduling overhead.

Adaptive scheduling is most beneficial when differences
in worker performance are substantial and workloads
contain enough computation to amortize distributed overhead.

The system does not assume that using additional workers
always improves performance.

The reference implementation prioritizes experimental
transparency, reproducibility, and support for existing
consumer-grade hardware.
