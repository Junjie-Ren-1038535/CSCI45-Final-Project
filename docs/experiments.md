
# Experimental Evaluation

## 1. Research questions

The OptiWeave experiments investigate:

1. Whether heterogeneous workload allocation improves
   distributed execution throughput.
2. Whether reduced-precision gradient communication
   mitigates network communication bottlenecks.
3. Whether multiple heterogeneous GPUs can outperform
   a stronger individual GPU.
4. How batch size affects throughput and convergence.
5. How Python and Julia implementations compare across
   representative numerical operations.

## 2. Heterogeneous GPU training

| Configuration | Tokens/sec |
|---|---:|
| RTX 3060 baseline | 74,429 |
| GTX 1050 baseline | 14,841 |
| Standard DDP | 13,922 |
| Adaptive DDP | 18,306 |
| Adaptive DDP with FP16 communication | 29,440 |

Adaptive allocation improved throughput by approximately
31.5% relative to standard heterogeneous DDP.

Combining adaptive allocation with FP16 communication
produced approximately 2.11x standard DDP throughput.

However, the optimized distributed configuration did not
outperform the RTX 3060 baseline in this initial setting.

## 3. Communication performance

The reference cluster uses Gigabit Ethernet.

For an all-reduce operation containing 8,981,760 elements:

| Metric | FP32 | FP16 |
|---|---:|---:|
| Payload | 34.26 MiB | 17.13 MiB |
| Mean latency | 336.78 ms | 173.71 ms |

FP16 communication reduced the payload size by 50%
and measured communication latency by approximately 48.4%.

This optimization reduces communication precision rather
than changing the entire training computation to FP16.

## 4. Repeated large-batch experiments

Each configuration was evaluated across three trials.

The global batch size was 1,024, with 64 measured steps
and 16,777,216 measured tokens per trial.

| Metric | Single GPU | Manual adaptive | Automatic adaptive |
|---|---:|---:|---:|
| Mean tokens/sec | 80,069.32 | 89,559.02 | 89,823.23 |
| Standard deviation | 48.87 | 94.20 | 58.34 |
| Coefficient of variation (%) | 0.061 | 0.105 | 0.065 |
| End-to-end tokens/sec | 76,999.26 | 86,332.00 | 86,585.72 |
| Validation loss | 7.08946 | 7.08533 | 7.08641 |

Automatic adaptive allocation achieved 12.18% higher
training throughput and 12.45% higher end-to-end
throughput than the single RTX 3060 configuration.

The automatic allocation assigned 860 samples to the
RTX 3060 and 164 samples to the GTX 1050.

Manual allocation assigned 864 and 160 samples,
respectively.

The small difference between automatic and manual
allocation does not establish general superiority of
the automatic scheduling method.

## 5. Throughput and convergence

Approximately 100 million training tokens were processed
for each batch-size configuration.

| Global batch | Tokens/sec | Validation loss |
|---|---:|---:|
| 128 | 57,933 | 4.6877 |
| 256 | 69,846 | 4.9416 |
| 512 | 72,253 | 5.2823 |
| 1024 | 82,688 | 5.7004 |

Increasing batch size improved throughput but reduced
convergence quality under the tested fixed-token budget.

Larger batches also resulted in fewer optimizer updates.

Batch size 128 was selected for production training
because it provided the lowest observed validation loss
among these configurations.

## 6. Production pretraining

| Metric | Stage 1 | Stage 2 |
|---|---:|---:|
| Cumulative training tokens | 1,000,013,824 | 2,000,027,648 |
| Final validation loss | 4.0084 | 3.9551 |
| Final perplexity | 55.06 | 52.20 |
| Cumulative training hours | 4.82 | 9.64 |
| Mean training tokens/sec | 57,634 | 57,623 |

The second stage continued from the first stage's
training state.

The second stage reduced final validation perplexity
by approximately 5.19%.

Training hours represent accumulated measured training
time, not necessarily total elapsed wall-clock time.

## 7. Supervised fine-tuning

Both pretrained models were instruction-tuned using
the same prepared instruction dataset.

| Metric | 1B SFT | 2B SFT |
|---|---:|---:|
| Training steps | 2,250 | 2,250 |
| Example presentations | 287,694 | 287,694 |
| Supervised tokens | 8,005,533 | 8,005,533 |
| Final validation loss | 2.9552 | 2.9049 |
| Validation perplexity | 19.21 | 18.26 |

Length-aware batching and dynamic trimming reduced
processed token positions from 73,649,664 to 35,454,528.

This represents a reduction of approximately 51.86%
relative to fixed-length padding.

The reduction is a token-position accounting result,
not a directly measured runtime reduction.

## 8. Inference evaluation

Four model variants were evaluated using 19 questions
per model with identical decoding settings.

| Model | Median tokens/sec | Median latency | EOS rate |
|---|---:|---:|---:|
| Base 1B | 122.97 | 813 ms | 21.05% |
| Base 2B | 128.38 | 779 ms | 42.11% |
| SFT 1B | 162.03 | 231 ms | 94.74% |
| SFT 2B | 171.53 | 145 ms | 100% |

Instruction fine-tuning improved response termination
and reduced observed repetition.

The 2B instruction-tuned model was selected for the
research playground.

The model still produces incorrect factual answers
and demonstrates limited context comprehension.

Differences in generated response length influence
the observed latency and throughput measurements.

## 9. Python and Julia benchmarks

The cross-language experiments evaluate six operations,
four matrix sizes, two floating-point precisions,
and four BLAS thread counts.

The benchmark contains 192 paired configurations
and 7,680 measured execution timings.

| Outcome | Configurations |
|---|---:|
| Python faster | 148 |
| Julia faster | 16 |
| Similar | 28 |

The geometric mean Julia speedup relative to Python
was 0.631x.

Equivalently, Python achieved a geometric mean speedup
of approximately 1.584x.

The results characterize the tested implementations
and numerical libraries rather than universal language
performance.

## 10. Negative results and limitations

Not all distributed configurations improved performance.

Equal GPU workload distribution caused synchronization
and load imbalance problems.

Small computational workloads could perform better on
one GPU because distributed overhead exceeded the
benefit of additional hardware.

Larger training batches increased throughput but
produced worse validation loss in the tested
fixed-token experiments.

The cross-language benchmark used one full sweep with
repeated measurements within each configuration.

The language model evaluation was limited in size and
does not establish general factual reliability.

## 11. Conclusion

The experiments demonstrate that heterogeneous hardware
can provide useful distributed machine learning throughput
when workload allocation and communication overhead
are explicitly considered.

The observed improvements are conditional on workload
size, hardware performance, network bandwidth, and
training configuration.

OptiWeave provides an experimental framework for
investigating these trade-offs.
