#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
make all
mkdir -p results
optimizer=${5:-sgd}
case "$optimizer" in sgd) prefix=results/mnist;; adam) prefix=results/mnist-adam;; *) echo "Unknown optimizer: $optimizer" >&2; exit 1;; esac
{
    date -u
    uname -smr
    "${CC:-gcc}" --version | head -n 1
    lscpu | grep -E '^(Architecture|Model name|CPU\(s\)):' || true
    sha256sum data/train-images-idx3-ubyte data/train-labels-idx1-ubyte data/t10k-images-idx3-ubyte data/t10k-labels-idx1-ubyte
} > "$prefix-environment.txt"
./build/test_gradient | tee "$prefix-gradient-check.txt"
/usr/bin/time -f 'peak_rss_kib=%M\nprocess_wall_seconds=%e' -o "$prefix-memory.txt" \
    ./build/train_mnist data/train-images-idx3-ubyte data/train-labels-idx1-ubyte data/t10k-images-idx3-ubyte data/t10k-labels-idx1-ubyte "${1:-10}" "${2:-64}" "${3:-0.1}" "${4:-128}" - "$optimizer" | tee "$prefix-training.log"
cat "$prefix-memory.txt"
