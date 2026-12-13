#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
epochs=${1:-10}
repeats=${2:-3}
optimizer=${3:-sgd}
case "$optimizer" in sgd) lr=0.1;; adam) lr=0.001;; *) echo 'Use sgd or adam' >&2; exit 1;; esac
[[ $repeats =~ ^[1-9][0-9]*$ && $epochs =~ ^[1-9][0-9]*$ ]] || exit 1
read -r -a threads <<< "${THREADS:-1 2 4 8 12}"
[[ ${#threads[@]} -gt 0 && ${threads[0]} == 1 ]] || { echo 'THREADS must start with 1' >&2; exit 1; }
for p in "${threads[@]}"; do [[ $p =~ ^[1-9][0-9]*$ ]] || exit 1; done
compiler=${CC:-gcc}
simd=${SIMD:-none}
case "$simd" in none) suffix=;; auto|avx2) suffix=-$simd;; *) echo "Invalid SIMD mode" >&2; exit 1;; esac
if [[ $simd != none ]]; then
    for flag in avx2 fma; do grep -qw "$flag" /proc/cpuinfo || { echo "CPU flag unavailable: $flag" >&2; exit 1; }; done
fi
make OPENMP=1 SIMD="$simd" CC="$compiler" all
out=${RESULTS_DIR:-results/openmp-$optimizer$suffix}
mkdir -p "$out"
export OMP_DYNAMIC=FALSE
{
    date -u
    uname -smr
    "$compiler" --version | head -n 1
    lscpu | grep -E '^(Architecture|Model name|CPU\(s\)):' || true
    printf 'epochs=%s repeats=%s optimizer=%s lr=%s batch=64 hidden=128 threads=%s\n' "$epochs" "$repeats" "$optimizer" "$lr" "${threads[*]}"
    printf 'simd=%s\n' "$simd"
    env | grep '^OMP_' | sort || true
    sha256sum data/train-images-idx3-ubyte data/train-labels-idx1-ubyte data/t10k-images-idx3-ubyte data/t10k-labels-idx1-ubyte
} > "$out/environment.txt"
printf 'threads,repeat,train_seconds,test_accuracy,inference_us_per_sample,peak_rss_kib\n' > "$out/runs.csv"
for ((r=1;r<=repeats;r++)); do
    # Reverse the order every other repeat to reduce systematic warm-up bias.
    for ((k=0;k<${#threads[@]};k++)); do
        j=$k; if ((r%2==0)); then j=$((${#threads[@]}-1-k)); fi
        p=${threads[j]}; prefix=$out/t${p}-r${r}
        echo "=== threads=$p repeat=$r ==="
        /usr/bin/time -f '%M' -o "$prefix-rss.txt" \
            "./build-omp$suffix/train_mnist" data/train-images-idx3-ubyte data/train-labels-idx1-ubyte data/t10k-images-idx3-ubyte data/t10k-labels-idx1-ubyte "$epochs" 64 "$lr" 128 - "$optimizer" "$p" | tee "$prefix.log"
        awk -v p="$p" -v r="$r" -v rss="$(cat "$prefix-rss.txt")" '/^final_train_loss=/ {for(i=1;i<=NF;i++){split($i,a,"=");v[a[1]]=a[2]} print p "," r "," v["total_train_seconds"] "," v["test_accuracy"] "," v["inference_us_per_sample"] "," rss; found=1} END{if(!found)exit 1}' "$prefix.log" >> "$out/runs.csv"
    done
done
median(){ sort -n | awk '{a[NR]=$1} END{if(!NR)exit 1; printf "%.9f\n", (a[int((NR+1)/2)]+a[int((NR+2)/2)])/2}'; }
printf 'threads,median_train_seconds,speedup,efficiency,median_test_accuracy,median_peak_rss_kib\n' > "$out/summary.csv"
base=$(awk -F, '$1==1{print $3}' "$out/runs.csv" | median)
for p in "${threads[@]}"; do
    t=$(awk -F, -v p="$p" '$1==p{print $3}' "$out/runs.csv" | median)
    a=$(awk -F, -v p="$p" '$1==p{print $4}' "$out/runs.csv" | median)
    m=$(awk -F, -v p="$p" '$1==p{print $6}' "$out/runs.csv" | median)
    awk -v p="$p" -v t="$t" -v b="$base" -v a="$a" -v m="$m" 'BEGIN{if(t<=0)exit 1;printf "%d,%.6f,%.4f,%.4f,%.6f,%.1f\n",p,t,b/t,b/t/p,a,m}' >> "$out/summary.csv"
done
cat "$out/summary.csv"
