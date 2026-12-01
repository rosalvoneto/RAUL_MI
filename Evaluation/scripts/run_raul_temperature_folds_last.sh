#!/usr/bin/env bash
# Run RAUL temperature sampling T=1 N=32 using last_policy.pth into NEW folders
# (*_temperature_last). Does NOT overwrite existing *_temperature/ (BEST) results.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT"

PY="${RAUL_MI_PYTHON:-${ROOT}/venv/bin/python}"
if [ ! -x "$PY" ]; then PY="$(command -v python3)"; fi
[[ -x "$PY" ]] || PY=python3

DATASET="both"
FOLDS="1,2,3,4,5"
TEMPS="1"
N_SAMPLES=32
SEED=12345
FORCE=0
SKIP_METRICS=0
CKPT_NAME="last_policy.pth"
OUT_SUFFIX="_temperature_last"

usage() {
  cat <<'EOF'
Usage: Evaluation/run_raul_temperature_folds_last.sh [options]
  --dataset zinc|dopamine|both   (default: both)
  --folds   1,2,3,4,5            (default: 1,2,3,4,5)
  --temps   1                    (default: 1)
  --n-samples 32
  --seed 12345
  --force                        regenerate even if raw_candidates exists
  --skip-metrics
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --dataset) DATASET="$2"; shift 2 ;;
    --folds) FOLDS="$2"; shift 2 ;;
    --temps) TEMPS="$2"; shift 2 ;;
    --n-samples) N_SAMPLES="$2"; shift 2 ;;
    --seed) SEED="$2"; shift 2 ;;
    --force) FORCE=1; shift ;;
    --skip-metrics) SKIP_METRICS=1; shift ;;
    -h|--help) usage; exit 0 ;;
    *) echo "Unknown arg: $1"; usage; exit 1 ;;
  esac
done

MASTER_LOG="${ROOT}/RAUL/results/run_raul_temperature_folds_last.log"
mkdir -p "${ROOT}/RAUL/results"
{
  echo "========================================================================"
  echo "RAUL temperature folds LAST  started=$(date -Is)"
  echo "dataset=$DATASET folds=$FOLDS temps=$TEMPS n=$N_SAMPLES seed=$SEED"
  echo "checkpoint=$CKPT_NAME out_suffix=$OUT_SUFFIX force=$FORCE"
  echo "========================================================================"
} | tee -a "$MASTER_LOG"

run_one() {
  local run_dir="$1"
  local out_dir="$2"
  local test_csv="$3"
  local train_csv="$4"
  local temp="$5"
  local ckpt="${run_dir}/${CKPT_NAME}"

  local tag="T${temp}_N${N_SAMPLES}"
  if [[ "$temp" == "1.0" || "$temp" == "1" ]]; then tag="T1_N${N_SAMPLES}"; fi
  if [[ "$temp" == "2.0" || "$temp" == "2" ]]; then tag="T2_N${N_SAMPLES}"; fi

  local raw="${out_dir}/raw_candidates_${tag}.csv"
  mkdir -p "$out_dir"

  if [[ ! -f "$ckpt" ]]; then
    echo "[ERR ] missing $ckpt — abort fold" | tee -a "$MASTER_LOG"
    return 1
  fi

  if [[ -f "$raw" && "$FORCE" -eq 0 ]]; then
    echo "[SKIP] $raw already exists" | tee -a "$MASTER_LOG"
  else
    echo "[RUN ] generation  ckpt=$ckpt T=$temp n=$N_SAMPLES out=$out_dir" | tee -a "$MASTER_LOG"
    "$PY" -m RAUL.generation.stochastic_sampler \
      --run_dir "$run_dir" \
      --checkpoint_path "$ckpt" \
      --test_csv "$test_csv" \
      --train_csv "$train_csv" \
      --n_samples "$N_SAMPLES" \
      --temperature "$temp" \
      --seed "$SEED" \
      --output_dir "$out_dir" \
      2>&1 | tee "${out_dir}/console_${tag}.log" | tee -a "$MASTER_LOG"
  fi

  if [[ "$SKIP_METRICS" -eq 1 ]]; then
    return 0
  fi

  local metrics_prefix="metrics_${tag}"
  if [[ -f "${out_dir}/${metrics_prefix}_summary.json" && "$FORCE" -eq 0 ]]; then
    echo "[SKIP] metrics ${out_dir}/${metrics_prefix}_summary.json" | tee -a "$MASTER_LOG"
  else
    echo "[RUN ] metrics     $raw" | tee -a "$MASTER_LOG"
    "$PY" -m Evaluation.shared_generation_metrics \
      --candidates_csv "$raw" \
      --train_csv "$train_csv" \
      --output_dir "$out_dir" \
      --output_prefix "$metrics_prefix" \
      2>&1 | tee "${out_dir}/metrics_${tag}.log" | tee -a "$MASTER_LOG"
  fi
}

datasets=()
case "$DATASET" in
  zinc) datasets=(zinc) ;;
  dopamine) datasets=(dopamine) ;;
  both) datasets=(zinc dopamine) ;;
  *) echo "bad --dataset $DATASET"; exit 1 ;;
esac

IFS=',' read -r -a FOLD_ARR <<< "$FOLDS"
IFS=',' read -r -a TEMP_ARR <<< "$TEMPS"

for ds in "${datasets[@]}"; do
  for fold in "${FOLD_ARR[@]}"; do
    if [[ "$ds" == "zinc" ]]; then
      run_dir="RAUL/results/zinc_small_fold${fold}"
      out_dir="RAUL/results/zinc_small_fold${fold}${OUT_SUFFIX}"
      test_csv="datasets/zinc_small/Zinc_Small_TST_fold${fold}.csv"
      train_csv="datasets/zinc_small/Zinc_Small_TRN_fold${fold}.csv"
    else
      run_dir="RAUL/results/dopamine_fold${fold}"
      out_dir="RAUL/results/dopamine_fold${fold}${OUT_SUFFIX}"
      test_csv="datasets/dopamine/Dopamine_TST_fold${fold}.csv"
      train_csv="datasets/dopamine/Dopamine_TRN_fold${fold}.csv"
    fi

    for temp in "${TEMP_ARR[@]}"; do
      run_one "$run_dir" "$out_dir" "$test_csv" "$train_csv" "$temp"
    done
  done
done

{
  echo "========================================================================"
  echo "RAUL temperature folds LAST  finished=$(date -Is)"
  echo "========================================================================"
} | tee -a "$MASTER_LOG"
