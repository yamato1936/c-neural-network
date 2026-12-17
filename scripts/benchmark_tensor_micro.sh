#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
epochs=${1:-10}
repeats=${2:-3}
simd=${SIMD:-avx2}
out=${RESULTS_DIR:-results/tensor-micro-$simd}
data=${DATA_DIR:-data}
memory=${MEMORY:-heap}
[[ $simd == avx2 ]] || { echo "Microkernel benchmark requires SIMD=avx2" >&2; exit 1; }
case "$memory" in heap|pool) ;; *) echo 'MEMORY must be heap or pool' >&2; exit 1;; esac
[[ $epochs =~ ^[1-9][0-9]*$ && $repeats =~ ^[1-9][0-9]*$ ]] || exit 1
case "$simd" in none) build=build;; auto|avx2) build=build-$simd; for flag in avx2 fma; do grep -qw "$flag" /proc/cpuinfo || { echo "CPU flag unavailable: $flag" >&2; exit 1; }; done;; *) exit 1;; esac
paths=("$data/train-images-idx3-ubyte" "$data/train-labels-idx1-ubyte" "$data/t10k-images-idx3-ubyte" "$data/t10k-labels-idx1-ubyte")
make OPENMP=0 SIMD="$simd" CC="${CC:-gcc}" all
mkdir -p "$out"
{
    date -u
    uname -smr
    "${CC:-gcc}" --version | head -n 1
    lscpu | grep -E '^(Architecture|Model name|CPU\(s\)):' || true
    printf 'epochs=%s repeats=%s simd=%s threads=1 memory=%s\n' "$epochs" "$repeats" "$simd" "$memory"
    git rev-parse HEAD
    sha256sum "${paths[@]}"
} > "$out/environment.txt"
for ((r=1;r<=repeats;r++)); do
    for opt in sgd adam; do
        case $(((r-1)%3)) in
            0) modes=(plain blocked micro);;
            1) modes=(blocked micro plain);;
            2) modes=(micro plain blocked);;
        esac
        for mode in "${modes[@]}"; do
            prefix="$out/$opt-$mode-r$r"
            /usr/bin/time -f '%M' -o "$prefix.rss" "./$build/train_tensor" "${paths[@]}" "$epochs" "$opt" "$memory" off "$mode" | tee "$prefix.log"
        done
    done
done
for opt in sgd adam; do
    for mode in plain blocked micro; do
        "./$build/train_tensor" "${paths[@]}" "$epochs" "$opt" "$memory" profile "$mode" | tee "$out/$opt-$mode-profile.log"
    done
done
python3 - "$out" "$repeats" <<'PY'
import csv, sys, statistics
from pathlib import Path
out, repeats = Path(sys.argv[1]), int(sys.argv[2])
rows = []
for opt in ('sgd', 'adam'):
    for mode in ('plain', 'blocked', 'micro'):
        for r in range(1, repeats+1):
            prefix = out / f'{opt}-{mode}-r{r}'
            line = next(x for x in prefix.with_suffix('.log').read_text().splitlines() if x.startswith('final_train_loss='))
            v = dict(x.split('=', 1) for x in line.split())
            rows.append(dict(optimizer=opt, kernel=mode, repeat=r, train_seconds=float(v['total_train_seconds']), test_accuracy=float(v['test_accuracy']), train_loss=float(v['final_train_loss']), inference_us_batch64=float(v['inference_us_per_sample']), peak_rss_kib=int(prefix.with_suffix('.rss').read_text())))
with (out/'runs.csv').open('w', newline='') as f:
    w=csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
summary=[]
for opt in ('sgd','adam'):
    base=statistics.median(r['train_seconds'] for r in rows if r['optimizer']==opt and r['kernel']=='plain')
    for mode in ('plain','blocked','micro'):
        group=[r for r in rows if r['optimizer']==opt and r['kernel']==mode]
        result=dict(optimizer=opt,kernel=mode)
        for k in ('train_seconds','test_accuracy','train_loss','inference_us_batch64','peak_rss_kib'):
            result['median_'+k]=statistics.median(r[k] for r in group)
        result['speedup_vs_plain']=base/result['median_train_seconds']
        summary.append(result)
with (out/'summary.csv').open('w', newline='') as f:
    w=csv.DictWriter(f,fieldnames=list(summary[0]));w.writeheader();w.writerows(summary)
print((out/'summary.csv').read_text(),end='')
PY
