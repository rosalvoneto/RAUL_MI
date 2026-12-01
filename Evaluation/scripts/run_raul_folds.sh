#!/usr/bin/env bash
# Sequential RAUL train + argmax eval (+ reward plot) over scaffold-split folds.
# Same hyperparameters as RAUL/train.py defaults (Masked PPO, seed=42, 12 epochs).
#
# Usage:
#   Evaluation/run_raul_folds.sh --dataset dopamine --folds 2,3,4,5
#   Evaluation/run_raul_folds.sh --dataset zinc --folds 1,2,3,4,5
#   Evaluation/run_raul_folds.sh --dataset dopamine --folds 3 --force
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$ROOT"
PY="${RAUL_MI_PYTHON:-${ROOT}/venv/bin/python}"
if [ ! -x "$PY" ]; then PY="$(command -v python3)"; fi
[[ -x "$PY" ]] || PY="$(command -v python3)"

DATASET="dopamine"
FOLDS="1,2,3,4,5"
SEED=42
EVAL_SEED=123
MAX_STEPS=10
FORCE=0
SKIP_EVAL=0
SKIP_PLOT=0

usage() {
  cat <<'EOF'
Usage: Evaluation/run_raul_folds.sh [options]
  --dataset dopamine|zinc     (default: dopamine)
  --folds   2,3,4,5           (default: 1,2,3,4,5)
  --seed    42
  --eval-seed 123
  --max-steps 10              episode horizon (explicit; matches paper protocol)
  --force                     retrain even if last_policy.pth exists
  --skip-eval
  --skip-plot
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --dataset) DATASET="$2"; shift 2 ;;
    --folds) FOLDS="$2"; shift 2 ;;
    --seed) SEED="$2"; shift 2 ;;
    --eval-seed) EVAL_SEED="$2"; shift 2 ;;
    --max-steps) MAX_STEPS="$2"; shift 2 ;;
    --force) FORCE=1; shift ;;
    --skip-eval) SKIP_EVAL=1; shift ;;
    --skip-plot) SKIP_PLOT=1; shift ;;
    --help|-h) usage; exit 0 ;;
    *) echo "Unknown arg: $1"; usage; exit 1 ;;
  esac
done

case "$DATASET" in
  dopamine)
    TRN_TMPL="datasets/dopamine/Dopamine_TRN_fold%d.csv"
    TST_TMPL="datasets/dopamine/Dopamine_TST_fold%d.csv"
    OUT_TMPL="RAUL/results/dopamine_fold%d"
    ;;
  zinc)
    TRN_TMPL="datasets/zinc_small/Zinc_Small_TRN_fold%d.csv"
    TST_TMPL="datasets/zinc_small/Zinc_Small_TST_fold%d.csv"
    OUT_TMPL="RAUL/results/zinc_small_fold%d"
    ;;
  *)
    echo "dataset must be dopamine or zinc, got: $DATASET"
    exit 1
    ;;
esac

MASTER_LOG="RAUL/results/run_raul_folds_${DATASET}.log"
mkdir -p RAUL/results
{
  echo "======== $(date -Iseconds) dataset=${DATASET} folds=${FOLDS} seed=${SEED} ========"
} | tee -a "$MASTER_LOG"

IFS=',' read -r -a FOLD_ARR <<< "$FOLDS"
t0_all=$(date +%s)

for f in "${FOLD_ARR[@]}"; do
  f="$(echo "$f" | tr -d '[:space:]')"
  TRN="$(printf "$TRN_TMPL" "$f")"
  TST="$(printf "$TST_TMPL" "$f")"
  OUT="$(printf "$OUT_TMPL" "$f")"
  if [[ ! -f "$TRN" || ! -f "$TST" ]]; then
    echo "Missing CSVs for fold ${f}: $TRN / $TST" | tee -a "$MASTER_LOG"
    exit 1
  fi
  mkdir -p "$OUT"
  echo "######## fold=${f} out=${OUT} ########" | tee -a "$MASTER_LOG"

  if [[ -f "${OUT}/last_policy.pth" && "$FORCE" -eq 0 ]]; then
    echo "SKIP train fold=${f} (last_policy.pth exists; use --force)" | tee -a "$MASTER_LOG"
  else
    t0=$(date +%s)
    "$PY" -m RAUL.train \
      --train_csv "$TRN" \
      --test_csv "$TST" \
      --seed "$SEED" \
      --max_steps "$MAX_STEPS" \
      --use_action_mask \
      --output_dir "$OUT" \
      2>&1 | tee "${OUT}/console.log" | tee -a "$MASTER_LOG"
    echo "TRAIN fold=${f} finished in $(( $(date +%s) - t0 ))s" | tee -a "$MASTER_LOG"
  fi

  if [[ "$SKIP_PLOT" -eq 0 && -f "${OUT}/epoch_metrics.csv" ]]; then
    "$PY" -m RAUL.plotting.plot_train_reward \
      --csv "${OUT}/epoch_metrics.csv" \
      --output "${OUT}/train_reward.png" \
      --train_only \
      --title "RAUL ${DATASET} fold${f} (Masked)" \
      2>&1 | tee -a "$MASTER_LOG"
  fi

  if [[ "$SKIP_EVAL" -eq 0 ]]; then
    t0=$(date +%s)
    "$PY" -m RAUL.evaluate \
      --run_dir "$OUT" \
      --test_csv "$TST" \
      --checkpoint last \
      --seed "$EVAL_SEED" \
      2>&1 | tee "${OUT}/eval_console.log" | tee -a "$MASTER_LOG"
    echo "EVAL fold=${f} finished in $(( $(date +%s) - t0 ))s" | tee -a "$MASTER_LOG"
  fi
done

echo "ALL DONE dataset=${DATASET} folds=${FOLDS} total_s=$(( $(date +%s) - t0_all ))" | tee -a "$MASTER_LOG"
