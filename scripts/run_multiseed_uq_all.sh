#!/usr/bin/env bash
# Persistently run the five outer seeds over three GPUs, then create the paper table.
set -u

root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$root"
mkdir -p results/multiseed_uq/logs

run_queue() {
    local gpu="$1"
    shift
    local seed
    local status=0
    for seed in "$@"; do
        echo "[$(date '+%F %T')] Starting seed ${seed} on GPU ${gpu}."
        if ! bash scripts/run_multiseed_uq_seed.sh "$seed" "$gpu"; then
            echo "[$(date '+%F %T')] Seed ${seed} failed on GPU ${gpu}."
            status=1
        fi
    done
    return "$status"
}

run_queue 1 0 3 > results/multiseed_uq/logs/gpu1_persistent.log 2>&1 & pid1=$!
run_queue 2 1 4 > results/multiseed_uq/logs/gpu2_persistent.log 2>&1 & pid2=$!
run_queue 3 2 > results/multiseed_uq/logs/gpu3_persistent.log 2>&1 & pid3=$!

status=0
wait "$pid1" || status=1
wait "$pid2" || status=1
wait "$pid3" || status=1

count=$(find results/multiseed_uq/raw -maxdepth 1 -name '*_seed*.pt' -type f | wc -l)
if [[ "$status" -eq 0 && "$count" -eq 20 ]]; then
    conda run --no-capture-output -n operator_gp python scripts/summarize_multiseed_uq.py \
        --input-dir results/multiseed_uq/raw \
        --output-dir results/multiseed_uq/summary \
        --seeds 0 1 2 3 4
else
    echo "[$(date '+%F %T')] Not summarizing: status=${status}, evaluations=${count}/20."
fi

exit "$status"
