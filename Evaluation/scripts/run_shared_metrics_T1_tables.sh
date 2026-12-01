#!/usr/bin/env bash
# Re-run shared_generation_metrics for all RAUL T=1 folds, then build tables A/B/C.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT"
PY="${RAUL_MI_PYTHON:-${ROOT}/venv/bin/python}"
if [ ! -x "$PY" ]; then PY="$(command -v python3)"; fi
[[ -x "$PY" ]] || PY=python3

LOG="RAUL/results/run_shared_metrics_T1_tables.log"
{
  echo "========================================================================"
  echo "shared_generation_metrics T=1 all folds  started=$(date -Is)"
  echo "========================================================================"
} | tee "$LOG"

run_metrics() {
  local out_dir="$1" train_csv="$2"
  local raw="${out_dir}/raw_candidates_T1_N32.csv"
  if [[ ! -f "$raw" ]]; then
    echo "[ERR ] missing $raw" | tee -a "$LOG"
    return 1
  fi
  echo "[RUN ] metrics $raw" | tee -a "$LOG"
  "$PY" -m Evaluation.shared_generation_metrics \
    --candidates_csv "$raw" \
    --train_csv "$train_csv" \
    --output_dir "$out_dir" \
    --output_prefix metrics_T1_N32 \
    2>&1 | tee -a "$LOG"
}

for f in 1 2 3 4 5; do
  run_metrics \
    "RAUL/results/zinc_small_fold${f}_temperature" \
    "datasets/zinc_small/Zinc_Small_TRN_fold${f}.csv"
done

for f in 1 2 3 4 5; do
  run_metrics \
    "RAUL/results/dopamine_fold${f}_temperature" \
    "datasets/dopamine/Dopamine_TRN_fold${f}.csv"
done

echo "[RUN ] compose tables A/B/C" | tee -a "$LOG"
"$PY" Evaluation/compose_paper_tables_ABC_raul_T1.py 2>&1 | tee -a "$LOG"

echo "finished=$(date -Is)" | tee -a "$LOG"
