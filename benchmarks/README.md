
# OptiWeave Cross-Language Benchmarks

## Overview

This benchmark suite compares numerical computing and machine
learning operations implemented in Python and Julia.

The objective is to evaluate execution performance under
controlled computational workloads, precision settings,
matrix dimensions, and BLAS thread counts.

## Operations

- Matrix multiplication
- Matrix addition
- ReLU activation
- Softmax activation
- Linear transformation
- Mean squared error

## Experimental configuration

- Matrix dimensions: 256, 512, 1024, 2048
- Floating-point precision: Float32 and Float64
- BLAS threads: 1, 2, 4, 8
- Warmup iterations: 5
- Measured iterations: 20
- Configurations per language: 192
- Total measured execution timings: 7,680

Both implementations use deterministic input generation.
Numerical agreement was verified across 36 smaller
validation configurations.

## Installation

Python 3.11:

```bash
python -m pip install -r benchmarks/requirements.txt
```

Julia:

```bash
julia --project=benchmarks/julia \
    -e 'using Pkg; Pkg.instantiate()'
```

## Numerical validation

Run from the repository root:

```bash
julia --project=benchmarks/julia \
    --threads=1 benchmarks/julia/export_validation.jl

PYTHONPATH=. python tests/benchmarks/test_cross_language.py
```

## Python benchmarks

```bash
python -m benchmarks.python.run \
    --sizes 256 512 1024 2048 \
    --threads 1 2 4 8 \
    --dtypes float32 float64 \
    --warmup 5 \
    --iterations 20 \
    --output results/cross_language/python_full.json
```

## Julia benchmarks

```bash
julia --project=benchmarks/julia \
    --threads=1 benchmarks/julia/run.jl \
    --sizes 256,512,1024,2048 \
    --threads 1,2,4,8 \
    --dtypes float32,float64 \
    --warmup 5 \
    --iterations 20 \
    --output results/cross_language/julia_full.json
```

Run the two benchmark suites sequentially on the same
machine to avoid resource contention.

## Comparison and visualization

```bash
python benchmarks/comparison/compare.py

python benchmarks/comparison/visualize.py
```

## Results

The completed benchmark sweep produced the following outcomes:

| Metric | Result |
|---|---:|
| Paired configurations | 192 |
| Python wins | 148 |
| Julia wins | 16 |
| Similar performance | 28 |
| Geometric mean Julia speedup | 0.631x |
| Geometric mean Python speedup | 1.584x |
| Maximum observed Julia speedup | 2.559x |

Speedup is defined as Python median execution time divided
by Julia median execution time.

A configuration is considered similar when its speedup
falls within the defined multiplicative 5% threshold.

## Limitations

The results characterize these specific implementations,
library versions, hardware, and experimental conditions.

They do not establish that either programming language
is universally faster.

The full benchmark sweep was performed once, with multiple
timing measurements per configuration. Independent repeated
sweeps and randomized execution order would provide
stronger evidence.

Numerical validation was performed on smaller matrices,
rather than every full benchmark configuration.
