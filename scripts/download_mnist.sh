#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p data
base=https://storage.googleapis.com/cvdf-datasets/mnist
files=(train-images-idx3-ubyte train-labels-idx1-ubyte t10k-images-idx3-ubyte t10k-labels-idx1-ubyte)
for f in "${files[@]}"; do
    if [[ ! -s data/$f ]]; then
        curl --fail --location --retry 3 "$base/$f.gz" -o "data/$f.gz.part"
        gzip -dc "data/$f.gz.part" > "data/$f.part"
        mv "data/$f.part" "data/$f"
        rm "data/$f.gz.part"
    fi
done
# Canonical IDX lengths (header plus payload).
expected=(47040016 60008 7840016 10008)
for i in "${!files[@]}"; do
    [[ $(wc -c < "data/${files[$i]}") -eq ${expected[$i]} ]] || { echo "Invalid file size: data/${files[$i]}" >&2; exit 1; }
done
