# Neural Network from Scratch in C

## Project Overview

A CPU-only educational neural network library in C11, using only the C standard library (including libm). No external ML or linear algebra framework is required.

## Features

- Row-major matrices, multiplication, transpose, elementwise operations and deterministic SplitMix64 RNG.
- Configurable fully connected networks, ReLU, stable softmax, cross-entropy.
- Manual backpropagation, mini-batch SGD, He and Xavier initialization.
- MNIST IDX loader, normalization, shuffling, per-epoch metrics.
- Matrix, XOR, gradient, numerical stability, IDX tests and sanitizers.

## Mathematical Foundations

Row-vector forward propagation:

$$z_l=a_{l-1}W_l+b_l,\qquad a_l=\max(0,z_l)$$

For the final layer, with $m=\max_j z_j$:

$$p_j=\frac{e^{z_j-m}}{\sum_k e^{z_k-m}}$$

Stable cross-entropy for label $y$:

$$L=-\log p_y=(m-z_y)+\log\sum_k e^{z_k-m}$$

Backpropagation:

$$\delta_L=p-\operatorname{onehot}(y)$$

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

## Experimental Results

Local Linux x86-64 pre-upload run: GCC 14.2.0, Intel Xeon Platinum 8573C.

| Test | Result |
|---|---|
| Matrix / RNG | PASS |
| XOR | 4/4, loss 0.001930914859 |
| Gradient check (39 parameters) | max absolute error 1.159448231869e-11, threshold 1e-7 |
| SGD loss decrease / extreme logits | PASS |
| IDX parsing / normalization / shuffle | PASS |
| ASan + UBSan | PASS on tests and synthetic training |

Gradient check uses central finite differences (step 1e-5) on batch-mean loss.

## Benchmark

**Synthetic IDX fixture, not MNIST.** 1,000 artificial training and 200 artificial test images, three epochs, batch size 64, learning rate 0.1.

| Metric | Synthetic fixture | Real MNIST |
|---|---:|---|
| Test accuracy | 100% | Not measured |
| Final training loss | 0.156424807 | Not measured |
| Training time excluding evaluation | 0.024800 s | Not measured |
| Final inference time | 0.000746 s | Not measured |
| Inference per sample | 3.728 us | Not measured |
| Peak process RSS | 3328 KiB | Not measured |
| Parameters | 101770 | 101770 (architecture) |

The execution environment could not download real MNIST. The 95% target remains unverified. Run the benchmark script to record real measurements, dataset SHA-256 hashes, gradient error, environment, and per-epoch results under results/. Inference includes normalization and prediction; training includes shuffling and updates but excludes evaluation.

## Limitations

CPU-only dense layers, double precision, sequential sample-wise gradient accumulation. No autograd, convolution, checkpoints, Adam or explicit SIMD/OpenMP. The mutable network is not thread-safe; API callers must provide valid initialized objects and correctly sized input buffers. Test accuracy is reported each epoch for demonstration, not for hyperparameter selection; use a validation split for tuning. Wall-clock timings vary by machine.

## Future Work

Real MNIST benchmark, model serialization, Adam, OpenMP/SIMD, PyTorch comparison, automatic differentiation.

## License

MIT.
