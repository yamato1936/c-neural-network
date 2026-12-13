#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
make all
mkdir -p results
{
    date -u
    uname -a
    "${CC:-gcc}" --version | head -n 1
    lscpu | grep -E '^(Architecture|Model name|CPU\(s\)):' || true
    sha256sum data/train-images-idx3-ubyte data/train-labels-idx1-ubyte data/t10k-images-idx3-ubyte data/t10k-labels-idx1-ubyte
} > results/mnist-environment.txt
./build/test_gradient | tee results/mnist-gradient-check.txt
/usr/bin/time -f 'peak_rss_kib=%M\nprocess_wall_seconds=%e' -o results/mnist-memory.txt \
    ./build/train_mnist data/train-images-idx3-ubyte data/train-labels-idx1-ubyte data/t10k-images-idx3-ubyte data/t10k-labels-idx1-ubyte "${1:-10}" "${2:-64}" "${3:-0.1}" "${4:-128}" | tee results/mnist-training.log
cat results/mnist-memory.txt
