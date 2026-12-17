# Neural Network from Scratch in C

## Project Overview

A CPU-only educational neural network library in C11, using only the C standard library (including libm). No external ML or linear algebra framework is required.

## Features

- Row-major matrices, multiplication, transpose, elementwise operations and deterministic SplitMix64 RNG.
- Configurable fully connected networks, ReLU, stable softmax, cross-entropy.
- Manual backpropagation, mini-batch SGD, He and Xavier initialization.
- MNIST IDX loader, normalization, shuffling, per-epoch metrics.
- Matrix, XOR, gradient, numerical stability, IDX tests and sanitizers.
- Versioned binary model serialization and standalone MNIST inference.
- Adam optimizer with bias-corrected first and second moment estimates; SGD remains the default.
- Optional OpenMP mini-batch parallelism with private worker gradients and scaling benchmarks.

## Mathematical Foundations

Row-vector forward propagation:

$$z_l=a_{l-1}W_l+b_l,\qquad a_l=\max(0,z_l)$$

For the final layer, with $m=\max_j z_j$:

$$p_j=\frac{e^{z_j-m}}{\sum_k e^{z_k-m}}$$

Stable cross-entropy for label $y$:

$$L=-\log p_y=(m-z_y)+\log\sum_k e^{z_k-m}$$

Backpropagation:

$$\delta_L=p-\mathrm{onehot}(y)$$

$$\delta_l=(\delta_{l+1}W_{l+1}^{\mathsf T})\odot\mathbf{1}_{z_l>0}$$

$$\nabla W_l=a_{l-1}^{\mathsf T}\delta_l,\qquad \nabla b_l=\delta_l$$

Mini-batch SGD with batch size $B$:

$$\theta\leftarrow\theta-\frac{\eta}{B}\sum_{i=1}^B\nabla_\theta L_i$$

Hidden weights use He uniform with bound $\sqrt{6/n_{in}}$; output weights use Xavier uniform with bound $\sqrt{6/(n_{in}+n_{out})}$. Biases start at zero.

## Architecture

- include/ and src/: headers and matrix, network, IDX implementations.
- examples/: XOR and MNIST executable examples.
- tests/: numerical tests and deterministic synthetic IDX fixtures.
- scripts/: dataset download and benchmarking.
- build/libcnn.a: generated static library.

The network API accepts arbitrary layer widths through nn_init. Hidden layers use ReLU and the final layer uses softmax. The default MNIST network is 784 → 128 → 10, with 101,770 trainable parameters. Buffers are allocated once; no per-sample heap allocations.

## Build Instructions

Linux/WSL2, GCC or Clang, GNU Make. Bash, curl, gzip and GNU time are only required for experiment scripts.

    make
    make test
    make smoke
    make sanitize

For Clang: make clean && make CC=clang

## Usage

    ./build/xor
    bash scripts/download_mnist.sh
    bash scripts/benchmark.sh 10 64 0.1 128

Arguments: epochs, batch size, learning rate, hidden width. Initialization and shuffle seeds: 42 and 123. The canonical MNIST split has 60,000 training and 10,000 test images.

### Save a trained model and run inference

    mkdir -p models
    ./build/train_mnist data/train-images-idx3-ubyte data/train-labels-idx1-ubyte data/t10k-images-idx3-ubyte data/t10k-labels-idx1-ubyte 10 64 0.1 128 models/mnist.bin
    ./build/infer_mnist models/mnist.bin data/t10k-images-idx3-ubyte data/t10k-labels-idx1-ubyte

The optional model path follows the hidden width; use `-` to skip saving. An optional optimizer name (`sgd` or `adam`) follows it. The inference executable loads the model without retraining. The C API exposes nn_save and nn_load; the latter accepts a zero-initialized or valid NN and leaves it unchanged on failure.

CNNMOD1 is a versioned binary format: eight magic bytes, a little-endian unsigned 64-bit width count, the layer widths, then row-major weights and biases for each layer encoded as little-endian IEEE binary64. It supports up to 64 widths and 10 million parameters. The default MNIST model occupies 814,200 bytes (40-byte header + 101,770 × 8 bytes). The format stores only architecture and parameters, not RNG state or training progress; it is not a complete training checkpoint. It has no checksum or atomic-write guarantee.

### Adam optimizer

Adam uses batch-mean gradients $g_t$, exponential moving averages and bias correction:

$m_t=\beta_1m_{t-1}+(1-\beta_1)g_t,\qquad v_t=\beta_2v_{t-1}+(1-\beta_2)g_t^2$

$\theta_t=\theta_{t-1}-\eta\frac{m_t/(1-\beta_1^t)}{\sqrt{v_t/(1-\beta_2^t)}+\epsilon}$

The CLI uses beta1=0.9, beta2=0.999, epsilon=1e-8. Optimizer state is allocated only for Adam and requires two doubles per parameter (1,628,320 bytes for the default model, excluding metadata). Initialize it once and free it before replacing the associated network. Model files do not store optimizer state.

    bash scripts/benchmark.sh 10 64 0.001 128 adam

SGD remains the default. Adam logs use results/mnist-adam-* and do not overwrite the SGD baseline. The script omits the hostname from newly generated environment logs.

### Optional OpenMP mini-batch training

The default build is dependency-free C11. The optional OpenMP build uses the compiler's OpenMP runtime and a separate build directory.

    make OPENMP=1
    make OPENMP=1 test
    make OPENMP=1 sanitize
    bash scripts/benchmark_openmp.sh 10 3 sgd

The benchmark arguments are epochs, repetitions, and optimizer. By default it tests 1, 2, 4, 8 and 12 threads, reverses order on alternating repetitions, and writes raw logs, environment metadata, per-run metrics and median summaries to results/openmp-sgd/. Use THREADS="1 2 4" to override the thread list (1 must be first). Use adam as the third argument for a separate Adam experiment. Use RESULTS_DIR to avoid overwriting existing experiment logs. The script requires a compatible compiler and OpenMP runtime, GNU time, Bash, awk and coreutils.

The optional final CLI argument to train_mnist is the thread count, default 1. One thread uses the existing sequential path. For more than one thread, weights and biases are shared read-only during a batch, while each worker has private activation, delta and gradient arrays. Workers process disjoint samples, synchronize, and reduce gradients in disjoint contiguous slices. Parameter updates occur only after all workers finish; both SGD and Adam are supported. An unavailable requested team size causes the batch to fail rather than silently benchmarking fewer threads. The workspace borrows the network parameters and must be freed before replacing/freeing the network.

Reduction changes floating-point addition order, so bit-identical results across thread counts are not guaranteed. Extra memory scales with thread count (roughly one FP64 gradient per parameter per worker plus scratch buffers). Evaluation/inference, input normalization and optimizer updates remain sequential. Speedup is median training time at one thread divided by median training time at p threads; efficiency is speedup/p. The small network and batch size may limit scaling because synchronization and memory traffic can dominate.

Local Linux verification: sequential and OpenMP builds passed tests; parallel loss, gradient and parameter-update comparisons for 1, 2 and 4 threads (including batches smaller than the team) passed for SGD and Adam. Maximum observed absolute gradient difference was 2.775557561563e-17 (tolerance 1e-12). OpenMP ASan/UBSan and synthetic SGD/Adam smoke tests passed, and the benchmark script generated valid summaries on a synthetic fixture. These sanitizers do not establish absence of data races. Real MNIST multi-thread performance is reported in the OpenMP scaling benchmark below.

### Optional AVX2/FMA kernels

The portable build remains the default. On x86-64 hosts exposing AVX2 and FMA, compare three build modes:

| SIMD | Description | OpenMP build directory |
|---|---|---|
| none | Portable C; compiler default -O3 auto-vectorization | build-omp |
| auto | C loops with -mavx2 -mfma; compiler auto-vectorization | build-omp-auto |
| avx2 | Same target flags, plus explicit 256-bit intrinsics | build-omp-avx2 |

Both non-default modes require CPU and OS support for AVX2/FMA; binaries do not perform runtime ISA dispatch. The benchmark script checks Linux CPU flags before building/running these variants. Check flags before manually running a non-default binary. No fast-math, reduced precision or external numerical libraries are used.

The new include/kernels.h implements contiguous FP64 AXPY, addition, dot product, and Adam updates. Four doubles are processed per vector, with unaligned loads/stores and scalar tails. The kernels are used in affine layers, gradient accumulation, hidden-layer backpropagation, SGD, Adam, matrix multiplication and OpenMP gradient reduction. Adam uses vector division and square root, not approximate reciprocals. ReLU and softmax remain unchanged.

    make OPENMP=1 SIMD=avx2 test
    make OPENMP=1 SIMD=avx2 sanitize

Compare with identical optimizer, hyperparameters and thread count; use fresh benchmark directories to preserve the original OpenMP results:

    for mode in none auto avx2; do
        SIMD=$mode THREADS="1 2" RESULTS_DIR=results/simd-sgd-$mode bash scripts/benchmark_openmp.sh 10 3 sgd
    done
    for mode in none auto avx2; do
        SIMD=$mode THREADS="1 2" RESULTS_DIR=results/simd-adam-$mode bash scripts/benchmark_openmp.sh 10 3 adam
    done

The modes run in separate blocks, not interleaved trials. Within each mode the thread order alternates. Compare matching thread counts across modes; the summary's speedup field is relative to that mode's one-thread baseline, not relative to the portable build.

Local Linux (Xeon Platinum 8573C) tests passed for portable, auto-vectorized OpenMP, and explicit AVX2/OpenMP builds. Explicit AVX2/OpenMP ASan/UBSan tests and synthetic SGD/Adam smoke tests passed. Kernel reference tests cover lengths 0 through 33, unaligned buffers, scalar tails, guard elements, and Adam calculations at an absolute tolerance of 1e-12. The explicit AVX2 gradient check had maximum absolute error 1.159448231869e-11; the parallel-vs-sequential gradient comparison had maximum error 5.551115123126e-17. Disassembly confirmed packed FMA instructions. All three benchmark modes generated valid summary CSVs using synthetic IDX data.

FMA and vector dot products can change rounding and summation order. Identical parameters or predictions across different ISA modes are not guaranteed. Real MNIST SIMD performance and accuracy are reported in the SIMD comparison below.

### PyTorch CPU reference benchmark

Python 3.11+ and a CPU PyTorch installation are optional dependencies for this comparison only. The C library and default build remain independent of Python and PyTorch.

    python3 -m venv .venv
    source .venv/bin/activate
    python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
    python scripts/benchmark_pytorch.py --smoke --epochs 3 --repeats 1
    python scripts/benchmark_pytorch.py --epochs 10 --repeats 3

The benchmark uses the same MNIST IDX data, FP64, 784 → 128 → 10 architecture, batch size 64, initial parameters and per-epoch shuffle order. A small C shared library exposes the existing initialization and Fisher-Yates routines through ctypes, so the reference uses the actual C RNG and weights rather than a separate reimplementation. PyTorch Linear stores transposed weight matrices; these are copied before training. Training uses batched Linear/ReLU/softmax-cross-entropy with autograd and standard unfused SGD (lr 0.1) or Adam (lr 0.001, beta1=0.9, beta2=0.999, eps=1e-8; foreach=False, fused=False).

The C configurations are selected from the previous SIMD experiment: auto for SGD, avx2 for Adam, both built with OpenMP. This requires an x86-64 Linux/WSL2 host exposing AVX2 and FMA. By default, each optimizer, one/two-thread setting and backend is measured three times in separate processes (24 training runs); the order of C and PyTorch is reversed in alternating repeats. PyTorch intra-op threads match the requested count, inter-op threads are fixed to one. C inference is sequential; PyTorch is measured both with batch size 1 and 64. Training times include shuffling, gathering/normalization, forward/backward, optimizer updates and online metrics; exclude initialization and evaluation. C uses its existing wall-clock timer, PyTorch a monotonic performance counter. The PyTorch epoch evaluation uses batches of 64, with an additional single-image evaluation after the final epoch. Batch-64 per-image time represents throughput, not single-image latency. RSS includes runtime and data for each process, not merely model memory. Thread semantics, Python overhead, BLAS and autograd are different, so this measures end-to-end implementations, not isolated kernel efficiency. The matched real-MNIST comparison below reports workload-specific speedups.

Results are written to results/pytorch/ (or results/pytorch-smoke/ for the synthetic fixture): environment.txt, per-run logs and RSS files, runs.csv and summary.csv. The speedup_vs_c column is matching C median divided by the backend median; values greater than one mean the backend was faster than C. Use --out to choose a new experiment directory, --threads 1 2 and --optimizers sgd adam to select configurations. Existing files of the same name in the output directory are overwritten.

Local verification on Linux with PyTorch 2.10.0+cpu: the synthetic fixture (1,000 training and 200 test samples, three epochs, one repetition) passed all four optimizer/thread pairs. The final parameters saved by C and PyTorch were compared directly using the CNNMOD1 binary layout; maximum absolute error was 1.856e-16 (tolerance 1e-8), and both backends achieved 100% synthetic accuracy. This validates the matched setup on the fixture, not real MNIST numerical parity or speed. Real MNIST PyTorch performance is reported in the matched benchmark below.

### Scalar reverse-mode automatic differentiation

The optional scalar tape API in include/autograd.h and src/autograd.c builds a dynamic directed acyclic graph from scalar FP64 expressions. Each node stores its forward value, gradient, two parent IDs and local partial derivatives. Nodes are appended only after their parents exist, so reverse insertion order is a valid reverse topological traversal; no recursive graph walk or separate sort is required. Shared parents accumulate contributions from all paths. ad_backward clears previous gradients, seeds the selected output with one, and applies the chain rule. Time and memory are O(N) for N nodes.

Supported primitives: leaf, add, subtract, multiply, divide, negate, exp, log, constant-exponent pow, ReLU and tanh. ReLU uses derivative zero at zero. Nonfinite values/partials, invalid operands and unsupported domains return AD_INVALID; a backward pass with invalid output or nonfinite accumulated gradient fails. IDs belong to a specific tape and expire on reset/free; stale IDs can alias newly allocated nodes and must not be reused. ad_reset retains allocated capacity, while ad_free releases it. A tape is mutable and must not be shared across threads. Operations are eager; changing parameters requires rebuilding the graph.

Example:

    ADTape t = {0};
    ADValue x = ad_leaf(&t, 2), y = ad_leaf(&t, 3);
    ADValue z = ad_add(&t, ad_mul(&t, x, y), x);
    if (ad_backward(&t, z)) {
        /* ad_value(&t,z) == 8, ad_grad(&t,x) == 4, ad_grad(&t,y) == 2 */
    }
    ad_free(&t);

Run:

    make
    ./build/test_autograd
    ./build/autograd_xor
    make test
    make sanitize

Local standalone GCC C11 tests of the four new files passed with -Wall -Wextra -Wpedantic -Werror at -O3 and with ASan/UBSan (including leak detection). The composed-function central-difference check (h=1e-5, tolerance 1e-8) had maximum absolute error 3.321354302699e-11. Tests cover shared nodes, repeated backward calls, disconnected outputs, invalid operands/domains, reset and a chain of 100,000 additions without recursion. A 2 → 4 → 1 tanh/linear MLP with 17 parameters trained on the four XOR examples using full-batch SGD (lr=0.05, 3,000 updates) and automatic derivatives only: 4/4 correct, final MSE 5.956386709509e-27. The integrated default C11 build was subsequently verified on the user's WSL2 environment: `make test` and `make sanitize` (ASan, UBSan and leak detection) passed, including the existing matrix, manual-gradient, IDX, serialization, Adam, kernel and sequential parallel-API tests, plus synthetic SGD/Adam training and model reload. The scalar autograd numerical error (3.321354302699e-11) and XOR MSE (5.956386709509e-27) reproduced exactly at the printed precision. Multi-thread OpenMP configurations were not rerun in this regression test.

This is a scalar autograd implementation, not tensor-level automatic differentiation. It is separate from the optimized dense network and does not change the MNIST or PyTorch benchmark results. Large scalar graphs have substantial per-operation memory overhead; tensor-level operators and batched differentiation are future work. The XOR result is a small training-set demonstration, not a generalization benchmark.

### Matrix-level (rank-2 tensor) autograd

The separate tensor.h / tensor.c API implements an eager FP64 tape for rank-2 matrices. Supported operations: matrix multiplication, same-shape elementwise add/subtract/multiply/divide, row-bias broadcasting, ReLU, tanh, sum, mean and stable batch-mean softmax cross entropy. Each operator is a graph node, not each scalar arithmetic operation. Gradients are accumulated in reverse insertion order; shared inputs are supported. Matrix multiplication uses the existing contiguous SIMD-capable AXPY/dot kernels. ReLU derivative at zero is zero. Leaves own copies of their input, gradients are allocated only where required, and reset releases matrix buffers while retaining node-array capacity. The tape is single-threaded, IDs are tape-local and invalidated by reset, and the backward seed must be scalar. No general N-dimensional broadcasting or higher-order derivatives.

For example, the MNIST training executable uses the graph X → MatMul → Bias → ReLU → MatMul → Bias → CrossEntropy. It initializes parameters using the existing NN initializer and copies tape gradients into the existing SGD/Adam optimizers, with batch divisor one because cross entropy already computes the mean. It never invokes nn_backward. Evaluation uses batches of 64 and does not allocate gradients. The default graph contains 11 nodes per training batch (five leaves and six operations). All arithmetic is FP64, batch size 64, architecture 784 → 128 → 10, seeds 42 and 123, learning rates 0.1 for SGD and 0.001 for Adam. The tensor trainer currently runs one thread, even when linked with the optional OpenMP runtime; SIMD can be enabled independently.

    make
    ./build/test_tensor
    make test
    make sanitize
    ./build/train_tensor data/train-images-idx3-ubyte data/train-labels-idx1-ubyte data/t10k-images-idx3-ubyte data/t10k-labels-idx1-ubyte 10 sgd
    ./build/train_tensor data/train-images-idx3-ubyte data/train-labels-idx1-ubyte data/t10k-images-idx3-ubyte data/t10k-labels-idx1-ubyte 10 adam

Local verification with the four new source/header files and locally reconstructed scalar implementations of the inspected existing interfaces: GCC C11 -O3 -Wall -Wextra -Wpedantic -Werror builds passed; 13-coordinate central-difference check max absolute error 1.474081967601e-11 (threshold 1e-7); manual gradient/loss comparison max absolute discrepancy 2.775557561563e-17 (threshold 1e-12). Shape/domain errors, shared nodes, repeated backward, no-grad leaves and extreme logits were tested. ASan/UBSan with leak detection passed the tensor test and both synthetic training runs. The 1,000/200-example artificial IDX fixture reached 100% test accuracy after three epochs, with final loss 0.156424807 (SGD) and 0.187570795 (Adam), matching the prior manual-path fixture at printed precision. The new files' published blob hashes match the tested local files. Network access prevented cloning the full repository in the initial test environment. The user subsequently verified the complete integrated repository on WSL2: `make test`, `make sanitize`, `make SIMD=avx2 test`, and `make SIMD=avx2 sanitize` all completed successfully. All four configurations reproduced tensor central-difference error 1.474081967601e-11 and tensor/manual gradient parity error 2.775557561563e-17 at the reported precision. Both sanitizer configurations (ASan, UBSan and leak detection) passed the existing tests, scalar/tensor autograd tests, model reload and synthetic SGD/Adam training on both manual and tensor paths; synthetic final losses matched at printed precision (SGD 0.156424807; Adam 0.187570795), with 100% synthetic test accuracy. These tests did not enable multi-thread OpenMP or run the full real MNIST dataset under sanitizers. Real MNIST tensor-autograd accuracy and performance are reported below.

Inference time for train_tensor is batch-64 throughput (logits and argmax, including tape construction and normalization), not batch-1 latency; the earlier PyTorch evaluation additionally computes softmax probabilities. Do not interpret the difference as a matched kernel benchmark. No speedup is claimed. Further work includes memory pooling, GEMM blocking, OpenMP tensor operators, arbitrary-rank tensors and a matched three-backend experiment.

### Tensor profiling and reusable buffer pool

The tensor tape supports two memory policies selected on a fresh zero-initialized tape with td_configure(tape, pool, profile). The default remains heap allocation (pool=0), with timing disabled. Pool mode reuses matrix buffers by allocation order, grows individual slots when necessary, zeroes the requested region on acquisition, and releases all retained storage on td_free. td_reset invalidates all node IDs in either mode; in pool mode it retains the buffers and resets the allocation cursor. This is a reusable buffer pool, not a contiguous arena. Leaves still copy data. The training and evaluation tapes are separate, since their graph allocation patterns differ. Pool memory is retained until destruction, so workloads with changing graph shapes may retain more memory than heap mode.

    ./build-avx2/train_tensor data/train-images-idx3-ubyte data/train-labels-idx1-ubyte data/t10k-images-idx3-ubyte data/t10k-labels-idx1-ubyte 10 sgd pool profile

The optional trailing arguments are heap|pool and off|profile. Existing commands retain heap/off behavior. Profiling reports training-only shuffle, normalization, tape reset, forward (including graph creation, loss and online accuracy), backward, gradient copy, optimizer and residual time. Nested buffer acquisition, leaf copy and tape reset times are diagnostic subsets, not additional stages to sum. Acquisition includes allocation or reuse/zeroing, and heap calloc can defer physical page initialization to later writes. The clock is C11 timespec_get(TIME_UTC), not monotonic; very short measurements and system-clock adjustments can affect timings. Buffer counts refer to successful matrix storage acquisitions, excluding node/slot metadata, dataset and optimizer allocations; retained_bytes is the training pool's allocated data capacity, not process RSS. The profiling runs are separate from timing runs to avoid instrumentation bias.

    make test
    make sanitize
    make SIMD=avx2 test
    make SIMD=avx2 sanitize
    bash scripts/benchmark_tensor_pool.sh 10 3

The benchmark defaults to AVX2/FMA (override SIMD=none or SIMD=auto), one thread, three repeated heap/pool trials per optimizer, alternating policy order, plus one separately profiled run per optimizer/policy. It records raw logs, GNU time peak RSS, environment and dataset hashes, runs.csv and summary.csv in results/tensor-pool-avx2/. RESULTS_DIR and DATA_DIR override output and IDX data paths. Python 3 is used only for CSV aggregation. Output files with the same names are overwritten.

Local focused tests using the new/modified source files and reconstructed existing portable dependencies (the full repository could not be cloned due to network DNS restrictions) passed with GCC C11 -O3 -Wall -Wextra -Wpedantic -Werror and ASan/UBSan with leak detection. The memory regression test exercised shared gradients, repeated backward, smaller batches, invalid operations and reset: 900 successful storage requests, 900 allocations in heap mode versus 9 allocations and 891 reuses in pool mode. The benchmark script completed on the artificial 1,000/200 IDX fixture (three epochs, one repetition, portable mode). Both optimizers preserved 100% synthetic accuracy and final loss (SGD 0.156424807, Adam 0.187570795) in both memory policies. Each training tape made 1,056 requests: heap allocated 1,056 times, pool allocated 22 times and reused 1,034 buffers, retaining 2,448,560 bytes. All four synthetic training policy/optimizer combinations also passed ASan/UBSan with leak detection. The synthetic single-run speedups (1.37x SGD, 1.21x Adam) are exploratory and not representative of real MNIST. Real MNIST AVX2 pool performance is reported below. The new memory-pool WSL2 regression and sanitizer logs remain unconfirmed.

### Selectable cache-blocked GEMM and kernel-level profiling

The tensor tape can select the original row-wise sparse-zero-skipping GEMM (plain, default) or a cache-blocked implementation (blocked) before its first node via td_set_gemm. Both modes use existing FP64 AXPY/dot kernels and support the same portable or optional explicit AVX2/FMA build. The new blocked kernel reuses panels of B across eight output rows, with K tiles of 32 and N tiles of 64. Backward computes dA = G B^T and dB = A^T G; the blocked mode retains a panel of dB while accumulating across the batch, while dA retains the existing dot-product algorithm. Arbitrary tail sizes, zero inputs, gradient accumulation and shared operands are supported. These initial tile sizes are a hypothesis, not a tuned optimum; this is cache blocking, not yet a register-blocked microkernel. No OpenMP tensor parallelism is introduced.

    make SIMD=avx2 test
    make SIMD=avx2 sanitize
    bash scripts/benchmark_tensor_gemm.sh 10 3

The optional final argument to train_tensor is plain|blocked. Existing commands keep plain mode. The benchmark fixes memory policy to heap by default (MEMORY=pool is optional), one thread, AVX2/FMA, identical initialization and data order, and compares three unprofiled runs of each optimizer/kernel combination with alternating order. It additionally executes four profiled runs; profile_gemm reports forward and backward matrix-multiplication kernel times and call counts, which are subsets of the existing stage timings, excluding allocation and forward finite-value checks. Expected counts for the ten-epoch MNIST workload: 18,760 forward and 18,760 backward calls (two per training batch). The timing excludes evaluation; profiling overhead and wall-clock limitations remain. Results are saved to results/tensor-gemm-avx2/ by default; use RESULTS_DIR for distinct experiments, and SIMD=none or SIMD=auto for alternative builds. The script reports median speedup_vs_plain, not relative to a historical run.

Standalone GEMM tests on local Linux passed with GCC C11 -Wall -Wextra -Wpedantic -Werror, both portable and explicit AVX2/FMA, and both builds under ASan/UBSan with leak detection. The six tested shapes include the MNIST first/second layers, a partial batch, and non-multiple tile sizes; tests compare forward, dA, and dB with long-double reference sums, verify nonzero destination accumulation, optional gradients and a shared operand. Maximum absolute error was 7.105427357601e-14 in all four configurations (threshold 1e-10). The three new source/test files published to GitHub have matching Git blob hashes with the tested local files. The local standalone test used the equivalent existing AXPY/dot primitives; DNS restrictions prevented cloning the full repository. The integrated tensor tests (now run for both modes), training smoke tests and the paired benchmark script have not been executed locally after integration. The real MNIST benchmark was subsequently executed on WSL2 and is reported below; integrated regression and sanitizer outputs remain unconfirmed.

### AVX2 register-blocked 4x8 GEMM

The selectable GEMM mode now accepts plain (0), blocked (1), or micro (2). The original modes and default behavior are unchanged. The microkernel in include/gemm_micro.h keeps a 4-by-8 output tile (32 doubles) in eight YMM accumulators across up to 128 reduction steps, using explicit AVX2/FMA intrinsics, unaligned loads/stores and zero-skipping. Remaining rows and columns use the existing AXPY kernel. The same kernel supports the transposed left operand in dB = A^T G using strides, without allocating a transposed copy. The dA = G B^T dot-product path is unchanged. The portable and auto-vectorized builds fall back to blocked mode if micro is selected; the three-way benchmark requires the explicit AVX2/FMA build. This remains single-threaded and is not a packed BLAS implementation.

    make test
    make sanitize
    make SIMD=avx2 test
    make SIMD=avx2 sanitize
    bash scripts/benchmark_tensor_micro.sh 10 3

The new benchmark holds memory policy (heap by default), seeds, batch size, precision and thread count fixed. For each optimizer, it rotates the order of plain, blocked and micro across three repeats (18 unprofiled runs total), then performs six separate profiled runs. It writes results/tensor-micro-avx2/summary.csv, runs.csv, per-run logs, RSS and environment/commit metadata. The speedup column uses the current plain median, not a historical result. MEMORY and RESULTS_DIR can override defaults. The earlier two-way benchmark script remains unchanged.

Local focused GCC C11 tests of the new microkernel and modified GEMM source, using equivalent existing AXPY/dot primitives, passed with -O3 -Wall -Wextra -Wpedantic -Werror in portable and explicit AVX2/FMA modes and with ASan/UBSan and leak detection in both modes. Dense and sparse inputs, six matrix shapes including MNIST layers and partial batches, offset buffers and guard values, accumulated and optional gradients, and shared-gradient aliasing were checked against long-double reference computations. Maximum absolute error: 1.222546369695e-13 (portable), 1.258073506483e-13 (AVX2), tolerance 1e-10. The three published source/test blobs were checked against local tested hashes. Disassembly of the AVX2 object contains FMA instructions. The tensor finite-difference/manual-parity test and smoke targets have been extended to all three modes; integrated builds and the three-way benchmark have not yet been executed here because the full repository clone failed due to DNS restrictions.

Exploratory local kernel-only timing on synthetic 64x784 times 784x128 data, with 100 calls per condition, including destination zeroing, using AVX2/FMA. These are average milliseconds per call from one sequential experiment, not real MNIST or robust performance estimates:

| Input | Kernel | Forward (ms) | dB (ms) |
|---|---|---:|---:|
| Dense | plain | 1.126 | 1.084 |
| Dense | blocked | 1.034 | 0.955 |
| Dense | micro | 0.479 | 0.526 |
| ~80% zero | plain | 0.379 | 0.389 |
| ~80% zero | blocked | 0.263 | 0.218 |
| ~80% zero | micro | 0.455 | 0.577 |

The microkernel can benefit dense workloads but may lose to the earlier zero-skipping loops on sparse inputs. These timings motivate a future shape/sparsity-aware dispatch experiment; they do not establish a real-MNIST training speedup. The matched real-workload measurements below support retaining plain as the default.

## Experimental Results

Tests passed on local Linux (GCC 14.2.0, Intel Xeon Platinum 8573C) and were reproduced on WSL2 (GCC 15.2.0, Intel Core i7-1355U) after the matrix test expectation was corrected in f0fe018.

| Test | Result |
|---|---|
| Matrix / RNG | PASS |
| XOR | 4/4, loss 0.001930914859 |
| Gradient check (39 parameters) | max absolute error 1.159448231869e-11, threshold 1e-7 |
| SGD loss decrease / extreme logits | PASS |
| IDX parsing / normalization / shuffle | PASS |
| ASan + UBSan | PASS on tests and synthetic training |

Gradient check uses central finite differences (step 1e-5) on batch-mean loss.

Serialization tests passed locally on Linux, including bit-identical XOR weights, biases and prediction probabilities after reload; rejection of malformed headers, invalid dimensions, NaN parameters, truncated files and trailing bytes; and preservation of the previous model when loading fails. Synthetic IDX training and independent inference both achieved 200/200 correct after saving/loading, including under ASan and UBSan. Real MNIST serialization was reproduced on WSL2: training and independent reload inference both achieved 9,751/10,000 correct (97.51%); training took 10.601563 s and independent inference took 0.081531 s (8.153 us/image). The user's `ls -lh` reported a 796K model file.

Adam reference-update tests passed for three updates on four parameters, with absolute tolerance 1e-12. Adam XOR achieved 4/4 correct with loss 0.000400745201 after 1,000 full-batch updates at learning rate 0.01. All tests and synthetic SGD/Adam training passed under ASan and UBSan in the local Linux environment. Real MNIST Adam performance is reported in the benchmark below.

## Benchmark

### MNIST (real dataset)

**97.51% test accuracy, 10.76 s training time, 8.17 us/image inference on a CPU.**

Measured on December 13, 2026 (UTC), using the implementation at commit f0fe018. Single run on an Intel Core i7-1355U, WSL2 Linux x86-64 (12 logical CPUs exposed), GCC 15.2.0, -O3, double precision, sequential execution. Architecture: 784 → 128 → 10. Training: 60,000 examples, 10 epochs, batch size 64, learning rate 0.1; test: 10,000 examples. Initialization seed 42, shuffle seed 123.

| Metric | Measured value |
|---|---:|
| Test accuracy | 97.51% (9,751/10,000) |
| Final epoch training accuracy (online) | 98.49% |
| Final epoch mean training cross-entropy | 0.055803655 |
| Total training time (excluding evaluation) | 10.762058 s |
| Full process wall time | 11.62 s |
| Final test inference time (10,000 images) | 0.081664 s |
| Mean inference time per image | 8.166 us |
| Peak process RSS (including dataset) | 58,112 KiB (56.75 MiB) |
| Trainable parameters | 101,770 |
| Maximum absolute gradient check error (39-parameter test network) | 1.159448231869e-11 |

| Epoch | Training loss | Training accuracy | Test accuracy | Training time (s) | Inference time (s) |
|---:|---:|---:|---:|---:|---:|
| 1 | 0.381005124 | 89.4267% | 93.65% | 1.024019 | 0.080831 |
| 2 | 0.201962415 | 94.2467% | 94.86% | 1.020805 | 0.079248 |
| 3 | 0.150675223 | 95.6983% | 95.99% | 1.040846 | 0.082610 |
| 4 | 0.120441260 | 96.5700% | 96.52% | 1.041288 | 0.079366 |
| 5 | 0.101252423 | 97.1483% | 96.86% | 1.027711 | 0.077901 |
| 6 | 0.087135515 | 97.5483% | 97.22% | 1.111288 | 0.080866 |
| 7 | 0.076636194 | 97.8667% | 97.26% | 1.092023 | 0.082473 |
| 8 | 0.068364580 | 98.0917% | 97.41% | 1.071932 | 0.094626 |
| 9 | 0.061471025 | 98.2550% | 97.45% | 1.180677 | 0.079360 |
| 10 | 0.055803655 | 98.4900% | 97.51% | 1.151470 | 0.081664 |

The pre-specified 95% accuracy target was exceeded at epoch 3. Training loss and accuracy are accumulated online as parameters are updated, not recomputed on the final model. Inference includes input normalization, forward pass and classification. The reported latency is an average over a sequential test pass, not an isolated latency distribution. RSS covers the entire process, not just model parameters. No comparison against an external framework or performance speedup is claimed.

Reproduce with:

    make
    make test
    make sanitize
    bash scripts/download_mnist.sh
    bash scripts/benchmark.sh 10 64 0.1 128

Dataset SHA-256 (uncompressed IDX files):

    ba891046e6505d7aadcbbe25680a0738ad16aec93bde7f9b65e87a2fc25776db  train-images-idx3-ubyte
    65a50cbbf4e906d70832878ad85ccda5333a97f0f4c3dd2ef09a8a9eef7101c5  train-labels-idx1-ubyte
    0fa7898d509279e482958e8ce81c8e77db3f2f8254e26661ceb7762c4d494ce7  t10k-images-idx3-ubyte
    ff7bcfd416de33731a308c3f266cc351222c34898ecbeaf847f06e48f7ec33f2  t10k-labels-idx1-ubyte

### Adam vs SGD (real MNIST)

Single WSL2 run, same architecture, dataset, batch size (64), initialization seed (42), shuffle seed (123), and 10 epochs. SGD learning rate 0.1; Adam learning rate 0.001, beta1=0.9, beta2=0.999, epsilon=1e-8. SGD is the previously recorded baseline, not an interleaved timing trial.

| Metric | SGD | Adam |
|---|---:|---:|
| Epoch 1 test accuracy | 93.65% | 95.31% |
| Epoch 3 test accuracy | 95.99% | 97.51% |
| Final test accuracy | 97.51% | 97.72% |
| Highest observed test accuracy (descriptive only) | 97.51% | 97.92% |
| Final online training loss | 0.055803655 | 0.020738453 |
| Final online training accuracy | 98.4900% | 99.4183% |
| Training time (excluding evaluation) | 10.762058 s | 17.199158 s |
| Final test inference time | 0.081664 s | 0.087133 s |
| Mean inference time/image | 8.166 us | 8.713 us |
| Peak process RSS | 58112 KiB | 59776 KiB |
| Full process wall time | 11.62 s | 18.13 s |

| Epoch | Adam training loss | Adam training accuracy | Adam test accuracy | Training seconds | Inference seconds |
|---:|---:|---:|---:|---:|---:|
| 1 | 0.304123132 | 91.4400% | 95.31% | 1.631368 | 0.097019 |
| 2 | 0.132493514 | 96.2167% | 96.63% | 1.644604 | 0.086450 |
| 3 | 0.091519682 | 97.3583% | 97.51% | 1.644964 | 0.089741 |
| 4 | 0.070234644 | 97.9933% | 97.50% | 1.709310 | 0.089240 |
| 5 | 0.055371919 | 98.3450% | 97.92% | 1.705225 | 0.092568 |
| 6 | 0.045817713 | 98.6433% | 97.70% | 1.677317 | 0.088260 |
| 7 | 0.036006145 | 98.9533% | 97.77% | 1.653424 | 0.087399 |
| 8 | 0.030091887 | 99.1067% | 97.90% | 1.803128 | 0.088095 |
| 9 | 0.024828303 | 99.2767% | 97.46% | 1.836246 | 0.085239 |
| 10 | 0.020738453 | 99.4183% | 97.72% | 1.893574 | 0.087133 |

Adam reached the SGD final accuracy of 97.51% after 4.920936 s of training (2.19x speedup to this observed threshold), but took 59.8% longer for all 10 epochs. Peak process RSS increased by 1664 KiB. Gradient check remained 1.159448231869e-11 maximum absolute error. These are single-run results with different learning rates; no general optimizer superiority or statistically significant accuracy difference is claimed. The epoch-10 endpoint is the primary result, not the best observed test score. The Adam environment log was not supplied, so its exact environment metadata is not independently confirmed.

Reproduce:

    bash scripts/benchmark.sh 10 64 0.001 128 adam

### OpenMP scaling (real MNIST)

Measured on the user's WSL2 machine on December 13, 2026, using the OpenMP implementation. The same 784 → 128 → 10 architecture, 60,000 training examples, 10,000 test examples, batch size 64, 10 epochs and fixed initialization/shuffle seeds were used. SGD learning rate: 0.1; Adam learning rate: 0.001. Three runs per thread count and optimizer (30 runs total), with alternating forward/reverse thread-count order. Timings exclude evaluation. Speedup is relative to the corresponding one-thread median, and efficiency is speedup divided by thread count.

| Threads | SGD median (s) | SGD speedup | SGD efficiency | SGD RSS (KiB) | Adam median (s) | Adam speedup | Adam efficiency | Adam RSS (KiB) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 10.590000 | 1.0000 | 100.00% | 58624 | 17.992600 | 1.0000 | 100.00% | 60160 |
| 2 | 8.313540 | 1.2738 | 63.69% | 60544 | 14.994700 | 1.1999 | 60.00% | 62208 |
| 4 | 9.088430 | 1.1652 | 29.13% | 61952 | 17.815700 | 1.0099 | 25.25% | 63488 |
| 8 | 10.042100 | 1.0546 | 13.18% | 64640 | 20.895300 | 0.8611 | 10.76% | 66304 |
| 12 | 17.647400 | 0.6001 | 5.00% | 67840 | 35.930200 | 0.5008 | 4.17% | 69504 |

All 15 SGD runs finished with 97.51% test accuracy and loss 0.055803655, and all 15 Adam runs finished with 97.72% and loss 0.020738453 (at the printed precision). The fastest median for both optimizers was at two threads: SGD training time decreased by 21.50% and Adam by 16.66%. Twelve threads instead increased training time. The 5-second SGD optimization target was not reached.

Individual training times (seconds), in repeat order:

| Threads | SGD run 1 | SGD run 2 | SGD run 3 | Adam run 1 | Adam run 2 | Adam run 3 |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 10.518234 | 10.590018 | 10.809875 | 17.834663 | 18.177380 | 17.992641 |
| 2 | 6.814626 | 8.313538 | 10.476261 | 14.552269 | 14.994705 | 17.390201 |
| 4 | 9.088430 | 9.507879 | 9.072580 | 17.581093 | 17.815686 | 19.563169 |
| 8 | 8.762021 | 11.031684 | 10.042101 | 29.152815 | 20.895348 | 20.369808 |
| 12 | 17.087173 | 17.968492 | 17.647353 | 35.930165 | 27.937652 | 50.593409 |

The results show negative scaling at higher thread counts for this workload. Synchronization, gradient-buffer traffic, sequential parameter updates, heterogeneous cores and frequency/scheduling effects are plausible contributors, but their individual costs have not been profiled. The substantial run-to-run variability limits generalization; the exact environment metadata and affinity settings for these runs were not provided. No claim of bit-identical parameters or race freedom is made.

Reproduce:

    bash scripts/benchmark_openmp.sh 10 3 sgd
    bash scripts/benchmark_openmp.sh 10 3 adam

### SIMD / AVX2 / FMA comparison (real MNIST)

36 runs on the user's WSL2 machine, three repetitions for each combination of optimizer (SGD or Adam), ISA mode (none, auto, avx2), and thread count (1 or 2). Same architecture, FP64, batch size 64, 10 epochs, fixed initialization and shuffle seeds, and optimizer-specific learning rates as above. The none mode still permits compiler auto-vectorization at -O3; auto and avx2 both use -mavx2 -mfma, with explicit intrinsics only in avx2.

| Optimizer | SIMD | Threads | Median train (s) | Median inference (us/image) | Median peak RSS (KiB) | Test accuracy |
|---|---|---:|---:|---:|---:|---:|
| SGD | none | 1 | 10.456611 | 8.218 | 58624 | 97.51% |
| SGD | none | 2 | 6.653157 | 7.704 | 60544 | 97.51% |
| SGD | auto | 1 | 7.724533 | 6.255 | 58624 | 97.51% |
| SGD | auto | 2 | 5.164349 | 5.606 | 60672 | 97.51% |
| SGD | avx2 | 1 | 7.798693 | 6.297 | 58624 | 97.51% |
| SGD | avx2 | 2 | 5.862225 | 5.858 | 60672 | 97.51% |
| Adam | none | 1 | 17.122491 | 7.893 | 60288 | 97.72% |
| Adam | none | 2 | 15.503321 | 9.728 | 62208 | 97.72% |
| Adam | auto | 1 | 17.038972 | 6.543 | 60288 | 97.72% |
| Adam | auto | 2 | 17.378348 | 12.013 | 62208 | 97.72% |
| Adam | avx2 | 1 | 12.691713 | 6.012 | 60160 | 97.72% |
| Adam | avx2 | 2 | 12.668901 | 6.645 | 62208 | 97.72% |

All 36 runs preserved the corresponding final accuracy and printed training loss (SGD 0.055803655; Adam 0.020738453). Relative to the same experiment's one-thread none baseline, the fastest measured median configuration was 2.025x faster for SGD (auto, two threads) and 1.352x for Adam (avx2, two threads). At the same thread count (two), auto SGD was 1.288x faster than none, and avx2 Adam was 1.224x faster than none. Explicit avx2 Adam was 1.343x faster than auto Adam at one thread. Auto SGD outperformed explicit avx2 SGD at two threads. AVX2 Adam at one and two threads was essentially tied; no reliable scaling gain is established.

Individual training times (s), in repeat order:

| Optimizer | SIMD | Threads | Run 1 | Run 2 | Run 3 |
|---|---|---:|---:|---:|---:|
| SGD | none | 1 | 10.684110 | 10.456611 | 10.425881 |
| SGD | none | 2 | 6.653157 | 6.694569 | 6.593242 |
| SGD | auto | 1 | 7.911469 | 7.590458 | 7.724533 |
| SGD | auto | 2 | 5.157305 | 5.164349 | 5.609648 |
| SGD | avx2 | 1 | 8.695077 | 7.798693 | 7.706433 |
| SGD | avx2 | 2 | 6.153910 | 5.862225 | 5.235952 |
| Adam | none | 1 | 17.474449 | 16.964067 | 17.122491 |
| Adam | none | 2 | 14.776468 | 15.503321 | 17.253608 |
| Adam | auto | 1 | 17.038972 | 16.760969 | 17.437056 |
| Adam | auto | 2 | 17.378348 | 19.651097 | 17.246951 |
| Adam | avx2 | 1 | 12.691713 | 13.713569 | 12.308839 |
| Adam | avx2 | 2 | 12.668901 | 11.442900 | 12.694485 |

Training excludes evaluation. Inference times are medians of the final sequential test-pass averages, not isolated latency percentiles. The 5 s SGD, 8 s Adam and 4 us/image median inference targets remain unmet. These modes were measured in separate blocks with only three repeats each, and frequency, temperature, CPU affinity and kernel-level timing were not controlled or supplied. Results describe this workload rather than general ISA performance; matching printed metrics do not establish bit-identical parameters. Reproduce using the SIMD comparison commands above.

### C vs PyTorch (real MNIST)

The matched CPU/FP64 benchmark described above produced the following median results (three repetitions per configuration according to the benchmark protocol). The C backend uses auto SIMD for SGD and explicit AVX2 for Adam. Both use the same model, data, initial weights and shuffle order.

| Optimizer | Threads | Backend | Training (s) | Test accuracy | Training loss | Inference batch 1 (us/image) | Inference batch 64 (us/image) | Peak RSS (KiB) |
|---|---:|---|---:|---:|---:|---:|---:|---:|
| SGD | 1 | C | 8.012683 | 97.51% | 0.055803655 | 6.055 | — | 58624 |
| SGD | 1 | PyTorch | 11.948065 | 97.51% | 0.055803655 | 40.468 | 7.111 | 382744 |
| SGD | 2 | C | 5.642651 | 97.51% | 0.055803655 | 5.744 | — | 60672 |
| SGD | 2 | PyTorch | 8.857209 | 97.51% | 0.055803655 | 38.322 | 5.778 | 382884 |
| Adam | 1 | C | 11.096468 | 97.72% | 0.020738453 | 5.492 | — | 60160 |
| Adam | 1 | PyTorch | 19.556349 | 97.72% | 0.020738453 | 39.719 | 7.608 | 387736 |
| Adam | 2 | C | 9.026302 | 97.72% | 0.020738453 | 6.054 | — | 62208 |
| Adam | 2 | PyTorch | 13.640854 | 97.72% | 0.020738453 | 40.081 | 5.158 | 388116 |

Relative to the matched PyTorch median, C training was 1.49x to 1.76x faster, sequential batch-1 inference 6.62x to 7.23x faster, and peak RSS 83.97% to 84.68% lower. The median test accuracy and training loss matched at the reported precision in every optimizer/thread configuration. These are summary statistics, not a claim of bit-identical parameters on real MNIST or agreement in every individual run.

PyTorch batch-64 inference reached 5.158 us/image in the two-thread Adam configuration, faster than the corresponding C sequential pass (6.054 us/image). C batched inference was not implemented or measured. The benchmark compares end-to-end implementations, including Python dispatch and runtime memory; PyTorch uses eager execution and non-fused, non-foreach optimizer updates. Results do not establish superiority over optimized PyTorch configurations, other architectures, dtypes, devices or workloads. Exact package version, environment metadata and per-run variability for this real-MNIST experiment were not included in the supplied summary; consult the original logs when reproducing.

Reproduce:

    python scripts/benchmark_pytorch.py --epochs 10 --repeats 3

### Matrix autograd on real MNIST

The user reproduced the integrated trainer on WSL2 with the default and explicit AVX2/FMA builds. Each configuration was run once, using the same 60,000/10,000 train/test split, FP64, 784 → 128 → 10 architecture, batch size 64, ten epochs, seeds and optimizer settings as the earlier experiments. All tensor operations are single-threaded.

| Optimizer | SIMD | Training (s) | Final training loss | Test accuracy | Final inference (s) | Batch-64 inference (us/image) |
|---|---|---:|---:|---:|---:|---:|
| SGD | none | 23.553441 | 0.055803655 | 97.51% | 0.114285 | 11.428 |
| SGD | avx2 | 20.972831 | 0.055803655 | 97.51% | 0.090668 | 9.067 |
| Adam | none | 29.817573 | 0.020738453 | 97.72% | 0.178257 | 17.826 |
| Adam | avx2 | 24.352887 | 0.020738453 | 97.72% | 0.093608 | 9.361 |

All four runs reproduced the corresponding manual-backpropagation training loss, online training accuracy and test accuracy at every epoch to the displayed precision. This is strong evidence of numerical consistency, not proof of bit-identical parameters. The 97% accuracy target for matrix autograd was reached. Explicit AVX2 reduced observed training time by 10.96% for SGD and 18.33% for Adam relative to the corresponding default single-run result.

For context, the earlier matched one-thread C-manual/PyTorch median training times were 8.012683/11.948065 seconds (SGD) and 11.096468/19.556349 seconds (Adam). The new single-run tensor timings are slower than those medians; these measurements are from separate experiments with different C execution paths and are not a controlled three-backend benchmark. Tensor evaluation is batched, unlike the manual path's batch-1 evaluation, and uses logits/argmax without softmax. Peak RSS and per-operation profiling were not measured here. Subsequent WSL2 regression and sanitizer tests passed in both the default and explicit AVX2/FMA configurations, as documented above.

Reproduction (default and explicit AVX2/FMA, on supported CPUs):

    make
    make SIMD=avx2
    mkdir -p results/tensor
    for opt in sgd adam; do
        ./build/train_tensor data/train-images-idx3-ubyte data/train-labels-idx1-ubyte data/t10k-images-idx3-ubyte data/t10k-labels-idx1-ubyte 10 "$opt" | tee "results/tensor/$opt.log"
        ./build-avx2/train_tensor data/train-images-idx3-ubyte data/train-labels-idx1-ubyte data/t10k-images-idx3-ubyte data/t10k-labels-idx1-ubyte 10 "$opt" | tee "results/tensor/avx2-$opt.log"
    done

### Real MNIST tensor buffer-pool experiment

WSL2, AVX2/FMA, one thread, FP64, 784 → 128 → 10, batch size 64, ten epochs. Three unprofiled trials per optimizer and memory policy, alternating policy order by repeat, followed by four separate profiled runs.

| Optimizer | Memory | Median training (s) | Test accuracy | Training loss | Batch-64 inference (us/image) | Peak RSS (KiB) | Speedup vs heap |
|---|---|---:|---:|---:|---:|---:|---:|
| SGD | heap | 13.071213 | 97.51% | 0.055803655 | 8.832 | 62524 | 1.0000 |
| SGD | pool | 13.034946 | 97.51% | 0.055803655 | 9.239 | 62464 | 1.0028 |
| Adam | heap | 16.197753 | 97.72% | 0.020738453 | 9.651 | 64120 | 1.0000 |
| Adam | pool | 16.688010 | 97.72% | 0.020738453 | 9.400 | 64000 | 0.9706 |

Individual training times (s), in repeat order:

| Optimizer | Memory | Run 1 | Run 2 | Run 3 |
|---|---|---:|---:|---:|
| SGD | heap | 13.071213 | 14.072237 | 12.730580 |
| SGD | pool | 13.034946 | 13.068947 | 12.565346 |
| Adam | heap | 17.391649 | 16.187561 | 16.197753 |
| Adam | pool | 15.728437 | 17.087035 | 16.688010 |

All 16 runs (including the profiled runs) preserved the corresponding epoch metrics at printed precision. SGD median training time decreased by only 0.28%; Adam increased by 3.03%. With three repeats and variable timings, these results do not establish a reliable end-to-end pool speedup or slowdown. The heap/pool comparison within this experiment is the appropriate control, rather than the slower historical tensor timings obtained in a different session.

Each profiled training tape requested 206,360 matrix buffers (22 per batch, 9,380 batches). Heap made 206,360 allocations; pool made 22 allocations and 206,338 reuses (99.9893% reduction in allocation count). Both requested a cumulative 22,963,391,680 bytes; this counts logical buffer acquisitions, not measured memory traffic or peak usage. Pool retained 2,448,560 bytes (2.335 MiB) of training-buffer capacity. Evaluation and metadata allocations are excluded from these counts.

Profiled training time, in seconds:

| Stage | SGD heap | SGD pool | Adam heap | Adam pool |
|---|---:|---:|---:|---:|
| Shuffle | 0.005134 | 0.005225 | 0.004600 | 0.005540 |
| Normalize | 0.485192 | 0.457585 | 0.517939 | 0.491341 |
| Reset | 0.103033 | 0.001562 | 0.107157 | 0.001537 |
| Forward | 6.244448 | 5.760560 | 6.237676 | 6.034571 |
| Backward | 5.274163 | 5.038806 | 5.199067 | 5.152416 |
| Gradient copy | 0.422737 | 0.383931 | 0.435257 | 0.427148 |
| Optimizer | 0.470987 | 0.456409 | 3.506959 | 3.560266 |
| Other | 0.003294 | 0.003766 | 0.003903 | 0.004039 |
| Total | 13.008988 | 12.107845 | 16.012558 | 15.676858 |

Nested diagnostic times (already included in stages):

| Diagnostic | SGD heap | SGD pool | Adam heap | Adam pool |
|---|---:|---:|---:|---:|
| Buffer acquisition/zeroing | 0.957048 | 0.761838 | 0.989149 | 0.854394 |
| Leaf copy | 0.889412 | 0.567166 | 0.883726 | 0.601795 |
| Tape reset | 0.102113 | 0.000499 | 0.106061 | 0.000650 |

Forward plus backward account for 89.19% of profiled SGD pool time and 71.36% of Adam pool time. These stages include graph management, buffer work and numerical checks, not only matrix multiplication. Adam optimizer updates alone account for 22.71% of Adam pool time. Eliminating measured leaf and gradient copy times alone, all else equal, gives an idealized speedup of at most 1.085x SGD / 1.070x Adam; doubling the speed of both entire forward and backward stages would yield approximately 1.80x / 1.55x (Amdahl model, not a prediction). Next priority: profile individual tensor operators and their backward kernels, then optimize GEMM/cache reuse or other demonstrated hotspots. Keep zero-copy changes separate for attribution. The previous 10 s SGD / 15 s Adam median targets remain unmet. New memory-pool regression/sanitizer output from WSL2 was not included in the supplied logs.

### Real MNIST cache-blocked GEMM experiment

The paired benchmark was executed on the user's WSL2 environment with AVX2/FMA, one thread, FP64, heap allocation, batch size 64, architecture 784 → 128 → 10 and ten epochs. Each unprofiled configuration was measured three times according to the benchmark protocol; four separate profiled runs followed.

| Optimizer | Kernel | Median training (s) | Test accuracy | Training loss | Batch-64 inference (us/image) | Peak RSS (KiB) | Speedup vs plain |
|---|---|---:|---:|---:|---:|---:|---:|
| SGD | plain | 14.420851 | 97.51% | 0.055803655 | 10.746 | 62532 | 1.0000 |
| SGD | blocked | 13.222523 | 97.51% | 0.055803655 | 9.800 | 62524 | 1.0906 |
| Adam | plain | 17.278973 | 97.72% | 0.020738453 | 10.077 | 64124 | 1.0000 |
| Adam | blocked | 16.755780 | 97.72% | 0.020738453 | 9.536 | 64120 | 1.0312 |

Median training time decreased by 8.31% for SGD and 3.03% for Adam, with unchanged median final loss and accuracy at printed precision and essentially unchanged peak RSS. Individual trial measurements and environment metadata were not included in the supplied summary, so variability and exact environment cannot be independently assessed.

Separately profiled runs, seconds:

| Stage | SGD plain | SGD blocked | Adam plain | Adam blocked |
|---|---:|---:|---:|---:|
| Shuffle | 0.005960 | 0.004815 | 0.004678 | 0.006907 |
| Normalize | 0.476613 | 0.442950 | 0.500043 | 0.650263 |
| Reset | 0.097890 | 0.090078 | 0.091579 | 0.138843 |
| Forward | 7.122763 | 6.476996 | 6.972090 | 8.483132 |
| Backward | 6.191945 | 5.508108 | 6.225348 | 6.996386 |
| Gradient copy | 0.403167 | 0.382758 | 0.433408 | 0.610123 |
| Optimizer | 0.459440 | 0.444566 | 3.595992 | 4.540608 |
| Other | 0.008493 | 0.003906 | 0.004464 | 0.005784 |
| Total | 14.766271 | 13.354177 | 17.827602 | 21.432045 |

Nested diagnostics (already included in stages):

| Diagnostic | SGD plain | SGD blocked | Adam plain | Adam blocked |
|---|---:|---:|---:|---:|
| GEMM forward | 4.279933 | 3.750029 | 4.074996 | 4.723376 |
| GEMM backward | 4.370667 | 3.716165 | 4.389706 | 4.692828 |
| Buffer acquisition | 0.948806 | 0.899658 | 1.020825 | 1.384390 |
| Leaf copy | 0.881306 | 0.836623 | 0.862323 | 1.131403 |
| Tape reset | 0.096883 | 0.089149 | 0.090360 | 0.137006 |

All four profiles recorded 18,760 GEMM forward calls, 18,760 backward calls, 206,360 buffer requests/allocations, zero reuses and 22,963,391,680 cumulative requested bytes. GEMM time decreased from 8.650600 to 7.466194 s in the SGD profile (13.69% reduction), but increased from 8.464702 to 9.416204 s in the Adam profile (11.24% increase). Most non-GEMM Adam stages also took longer in that run, consistent with a possible system-load or CPU-frequency confound; no hardware counters, frequency records or repeated profiles are available to establish the cause. The individual profiled runs should not be substituted for the unprofiled medians. In the SGD plain profile, GEMM accounted for 58.58% of training time; in the Adam plain profile, 47.48%. Amdahl's law therefore predicts idealized whole-run speedups of approximately 1.41x SGD and 1.31x Adam if GEMM alone becomes twice as fast, all else equal.

The 10 s SGD / 15 s Adam median targets remain unmet. Keep plain and blocked kernels selectable and benchmark any subsequent register-blocked kernel against both within a fresh experiment. The supplied output establishes successful real-MNIST execution and aggregate metrics, not integrated unit-test or sanitizer success for this revision; those logs are still needed.

### Real MNIST three-way GEMM experiment

WSL2, explicit AVX2/FMA, FP64, one thread, heap allocation, batch size 64, 784 → 128 → 10, ten epochs, three unprofiled repetitions per optimizer/kernel in rotated order, and one separate profiled run per condition.

| Optimizer | Kernel | Median training (s) | Test accuracy | Final training loss | Batch-64 inference (us/image) | Peak RSS (KiB) | Speedup vs plain |
|---|---|---:|---:|---:|---:|---:|---:|
| SGD | plain | 18.916522 | 97.51% | 0.055803655 | 14.015 | 62524 | 1.0000 |
| SGD | blocked | 20.202866 | 97.51% | 0.055803655 | 14.846 | 62532 | 0.9363 |
| SGD | micro | 35.616146 | 97.51% | 0.055803655 | 26.287 | 62528 | 0.5311 |
| Adam | plain | 23.556799 | 97.72% | 0.020738453 | 13.763 | 64116 | 1.0000 |
| Adam | blocked | 24.247595 | 97.72% | 0.020738453 | 12.874 | 64120 | 0.9715 |
| Adam | micro | 39.284939 | 97.72% | 0.020738453 | 25.157 | 64120 | 0.5996 |

Separate GEMM profiles (seconds):

| Optimizer | Kernel | Forward | Backward | Sum |
|---|---|---:|---:|---:|
| SGD | plain | 5.078622 | 4.934125 | 10.012747 |
| SGD | blocked | 5.350040 | 5.162560 | 10.512600 |
| SGD | micro | 12.664305 | 13.274899 | 25.939204 |
| Adam | plain | 5.238286 | 5.031380 | 10.269666 |
| Adam | blocked | 5.180238 | 4.942754 | 10.122992 |
| Adam | micro | 12.287920 | 12.795006 | 25.082926 |

Each profile recorded 18,760 forward and 18,760 backward GEMM calls. Micro increased median training time by 88.28% for SGD and 66.77% for Adam relative to plain; the profiled GEMM sums increased by approximately 2.59x and 2.44x respectively. Median final loss and accuracy were unchanged at printed precision. The prior blocked-kernel training advantage was not reproduced in this session. Plain remains the default. The historical synthetic dense-kernel improvement did not transfer to this workload. Plausible mechanisms include repeated scanning of sparse inputs across N tiles, zero-dependent branches, the strided left operand in weight-gradient GEMM, and poor cache reuse or register spills; none has been established as causal by these aggregate measurements. Next, benchmark actual training matrices by layer, operation and density, using paired kernel-only trials, before attempting adaptive dispatch. The supplied summary does not include individual trial times, CPU-frequency/affinity data, or integrated regression/sanitizer logs for this revision. The 10 s SGD / 15 s Adam targets remain unmet. Compare configurations within a session rather than attributing cross-session timing changes to code.

### Synthetic smoke benchmark (not MNIST)

The original Linux pre-upload smoke benchmark used 1,000 artificial training and 200 artificial test images, three epochs, batch size 64, learning rate 0.1. It reached 100% synthetic test accuracy, with final loss 0.156424807. The WSL2 run also passed the same synthetic training test under ASan and UBSan. This fixture verifies the training pipeline, not real-world classification accuracy.

## Limitations

CPU-only dense layers, double precision, sequential by default with optional OpenMP batch parallelism. Scalar and rank-2 matrix autograd are available as separate tape APIs; no arbitrary-rank tensor autograd, convolution or full training checkpoints. Optional AVX2/FMA kernels require a supported x86 CPU and OS. The mutable network is not thread-safe; API callers must provide valid initialized objects and correctly sized input buffers. Test accuracy is reported each epoch for demonstration, not for hyperparameter selection; use a validation split for tuning. Wall-clock timings vary by machine.

## Future Work

Repeated Adam/SGD comparisons across seeds, full training checkpoints, repeated performance benchmarks, OpenMP profiling and scaling improvements, SIMD profiling and further optimization, batched C kernels and broader PyTorch comparisons, matched three-backend benchmarking, real-training-matrix kernel benchmarking, sparsity-aware dispatch, register-blocked kernel tuning, zero-copy views and arbitrary-rank tensors.

## License

MIT.
