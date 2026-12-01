#!/usr/bin/env bash
# Roda folds 1..5 (ou lista) para um dataset × protocolo.
# Uso:
#   ./scripts/run_cv.sh --dataset dopamine --protocol rnn
#   FOLDS=1,2 ./scripts/run_cv.sh --dataset zinc --protocol graph_b
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

DATASET="dopamine"
PROTOCOL="rnn"
FOLDS="${FOLDS:-1,2,3,4,5}"
CONFIG="${DRUGEX_CONFIG:-}"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --dataset) DATASET="$2"; shift 2 ;;
    --protocol) PROTOCOL="$2"; shift 2 ;;
    --folds) FOLDS="$2"; shift 2 ;;
    --config) CONFIG="$2"; shift 2 ;;
    --help|-h)
      echo "Usage: $0 --dataset dopamine|zinc --protocol rnn|graph_a|graph_b|all [--folds 1,2,3] [--config path]"
      exit 0
      ;;
    *) echo "Arg desconhecido: $1"; exit 1 ;;
  esac
done

EXTRA=()
[[ -n "${CONFIG}" ]] && EXTRA+=(--config "${CONFIG}")

IFS=',' read -r -a FOLD_ARR <<< "${FOLDS}"
for f in "${FOLD_ARR[@]}"; do
  f="$(echo "$f" | tr -d '[:space:]')"
  echo "######## CV fold=${f} ########"
  if ! ./scripts/run_one.sh --dataset "${DATASET}" --fold "${f}" --protocol "${PROTOCOL}" "${EXTRA[@]}"; then
    echo "WATCHDOG: fold=${f} falhou — a continuar CV"
  fi
done

echo "CV DONE dataset=${DATASET} protocol=${PROTOCOL} folds=${FOLDS}"
