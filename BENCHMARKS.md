# CPU measurements

Intel Core i5-1135G7, Windows x64, GCC 14.2.0 native build, 16 FP32 lanes. One thread per implementation. These are local timings for the specified shapes. They exclude compilation and model setup. Run benchmark.py and benchmark_torch.py again on your hardware. Figures are microseconds per call, lower is better.

## Three-layer inference

Widths 256 → 256 → 256 → 128 with ReLU after the first two projections. NumPy 2.5.4 uses OpenBLAS 0.3.34.106.0. Both paths reuse output storage. NeuroWeave copies inputs to its workspace and returns a borrowed output. The NumPy version uses out= and in-place bias and ReLU operations. Every output is checked before measurement.

| Batch | Tiled row major | Persistent packed8 | Repack8 every call | Auto | NumPy | Auto speedup |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 10.81 | 10.95 | 36.75 | 10.86 | 18.46 | 1.70× |
| 8 | 34.36 | 29.61 | 56.88 | 30.76 | 51.01 | 1.66× |
| 32 | 131.15 | 105.50 | 141.70 | 112.00 | 220.55 | 1.97× |
| 128 | 458.60 | 375.95 | 439.40 | 397.85 | 574.55 | 1.44× |
| 512 | 1820.60 | 1549.40 | 1615.90 | 1676.60 | 2091.60 | 1.25× |

Repack8 calls sync before each forward. Its time includes the Python refresh calls. Batch 8 took 48% less time with cached packed8 weights. At batch 512 the saving fell to 4%. A packed copy uses about 640 KiB in addition to the canonical weights for this network. The batch 32 auto compile took 9.58 ms. Its measured 108.55 µs saving over NumPy would amortize that cost after roughly 89 calls if timings held. Auto chooses locally and can lose to a forced mode.

## Training

Batch 32, widths 256 → 256 → 128, one ReLU, mean squared error, forward, backward including input gradients, SGD and any required refresh. Final weights were compared against NumPy. The NumPy training code allocates temporaries. These are application timings, not isolated SGEMM measurements.

| Plain | Tiled | Persistent packed8 | Auto | NumPy |
|---:|---:|---:|---:|---:|
| 591.55 | 265.80 | 283.65 | 269.88 | 356.02 |

Auto selected tiled row-major for both projections. The optimizer changes every weight every step, so the compiler charges the refresh cost to training. Auto was 1.32× as fast as NumPy in this case.

## CPU PyTorch comparison

Eager PyTorch 2.15.0+cpu, inference mode, matched weights and inputs, no graph compiler. The NeuroWeave call returns an independent copy here. PyTorch consumes a tensor prepared before timing. Convolution uses channels-last storage. Values were checked for agreement. Times include Python module invocation. Other runtimes and compiled PyTorch may yield different results.

| Model | Input | NeuroWeave | PyTorch |
|---|---|---:|---:|
| Tanh RNN, hidden 64 | 8 × 32 × 64 | 93.13 | 618.60 |
| GRU, hidden 64 | 8 × 32 × 64 | 197.93 | 1558.60 |
| LSTM, hidden 64 | 8 × 32 × 64 | 267.47 | 477.97 |
| Four-head self-attention, noncausal | 4 × 64 × 128 | 853.50 | 1073.23 |
| 3 × 3 convolution, 32 filters, BN, ReLU | 4 × 28 × 28 × 3 | 294.47 | 326.00 |

The benchmark warms each path four times, rotates order and reports the median of 15 groups of calls. The PyTorch table takes a further median of three such runs per implementation. Timing varied substantially between runs on this laptop. See torch-results.json for all three. results.json contains a separate comparison among the library's own layouts, using causal attention and borrowed outputs. Avoid comparing absolute times across these separate runs.

## Checks

The 17 tests cover odd dimensions, shared recurrent weights, checkpoint reload, packed refreshes, incomplete batches, forward and backward comparisons, five losses and multi-step optimizer comparisons. Source builds for native AVX-512, AVX2 and baseline Windows x64 passed the suite. No ARM64 hardware was used.
