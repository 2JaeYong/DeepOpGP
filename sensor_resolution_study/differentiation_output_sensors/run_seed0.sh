#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "$0")" && pwd)"
GPU="${GPU:-0}"

for SENSORS in 12 24 48 96; do
  DATA="$ROOT/data/seed_0_m_${SENSORS}.pt"
  CHECKPOINT_DIR="$ROOT/checkpoints/seed_0/m_${SENSORS}"
  EVALUATION_DIR="$ROOT/evaluations/seed_0/m_${SENSORS}"

  python "$ROOT/generate_data.py" --output "$DATA" --num-output-sensors "$SENSORS" --seed 0
  python "$ROOT/train_data_gp.py" --data "$DATA" --output-dir "$CHECKPOINT_DIR" --gpu "$GPU" --seed 0
  python "$ROOT/evaluate.py" --data "$DATA" --checkpoint-dir "$CHECKPOINT_DIR" --output-dir "$EVALUATION_DIR" --gpu "$GPU" --seed 0
done

python "$ROOT/summarize.py" --evaluation-root "$ROOT/evaluations" --output-dir "$ROOT/summary"
