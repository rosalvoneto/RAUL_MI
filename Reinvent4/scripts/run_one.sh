#!/usr/bin/env bash
# Pipeline Mol2Mol dopamine/zinc fold (default: dopamine fold1, knobs seguros)
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

if ! command -v reinvent >/dev/null 2>&1; then
  # shellcheck disable=SC1091
  source "$(conda info --base)/etc/profile.d/conda.sh"
  conda activate reinvent4
fi

DATASET="dopamine"
FOLD=1
DEVICE="${REINVENT4_DEVICE:-cpu}"
N_SEEDS="${N_SEEDS:-16}"
BATCH_SIZE="${BATCH_SIZE:-2}"
MAX_STEPS="${MAX_STEPS:-50}"
NUM_SMILES="${NUM_SMILES:-32}"
SEED="${SEED:-42}"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --dataset) DATASET="$2"; shift 2 ;;
    --fold) FOLD="$2"; shift 2 ;;
    --device) DEVICE="$2"; shift 2 ;;
    --n-seeds) N_SEEDS="$2"; shift 2 ;;
    --batch-size) BATCH_SIZE="$2"; shift 2 ;;
    --max-steps) MAX_STEPS="$2"; shift 2 ;;
    --num-smiles) NUM_SMILES="$2"; shift 2 ;;
    --seed) SEED="$2"; shift 2 ;;
    *) echo "Arg desconhecido: $1"; exit 1 ;;
  esac
done

RUN_ID="${DATASET}_fold${FOLD}"

echo "=== run_one ${RUN_ID} seeds=${N_SEEDS} batch=${BATCH_SIZE} steps=${MAX_STEPS} ==="

python scripts/00_prepare_data.py \
  --run-id "$RUN_ID" --dataset "$DATASET" --fold "$FOLD" \
  --n-seeds "$N_SEEDS" --seed "$SEED"

python scripts/01_write_configs.py \
  --run-id "$RUN_ID" --device "$DEVICE" \
  --batch-size "$BATCH_SIZE" --max-steps "$MAX_STEPS" --min-steps 5 \
  --num-smiles "$NUM_SMILES"

python scripts/02_reinforce.py --run-id "$RUN_ID" --seed "$SEED"
python scripts/03_eval_tst.py --run-id "$RUN_ID" --seed "$SEED" \
  --num-smiles "$NUM_SMILES" --device "$DEVICE"

echo "=== DONE ${RUN_ID} ==="
cat "results/${RUN_ID}/eval_report.txt"
