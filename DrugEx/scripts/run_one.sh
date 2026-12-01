#!/usr/bin/env bash
# Pipeline paramétrico: um dataset × um fold × protocolo (rnn|graph_a|graph_b|all)
# Hiperparâmetros: DrugEx/config.yaml (override via CLI nos scripts ou env abaixo).
# Uso:
#   ./scripts/run_one.sh --dataset dopamine --fold 1 --protocol rnn
#   ./scripts/run_one.sh --dataset zinc --fold 2 --protocol graph_b --config config.yaml
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

DATASET="dopamine"
FOLD=1
PROTOCOL="all"
CONFIG="${DRUGEX_CONFIG:-${ROOT}/config.yaml}"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --dataset) DATASET="$2"; shift 2 ;;
    --fold) FOLD="$2"; shift 2 ;;
    --protocol) PROTOCOL="$2"; shift 2 ;;
    --config) CONFIG="$2"; shift 2 ;;
    --help|-h)
      echo "Usage: $0 --dataset dopamine|zinc --fold 1..5 --protocol rnn|graph_a|graph_b|all [--config path]"
      echo "Hiperparâmetros em config.yaml; opcional: FT_EPOCHS RL_EPOCHS GRAPH_FT_EPOCHS GRAPH_RL_EPOCHS N_POOL N_PER_LEAD"
      exit 0
      ;;
    *) echo "Arg desconhecido: $1"; exit 1 ;;
  esac
done

RUN_ID="${DATASET}_fold${FOLD}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-2}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-2}"
export DRUGEX_CONFIG="${CONFIG}"

if ! command -v conda >/dev/null 2>&1; then
  echo "conda não encontrado"; exit 1
fi
# shellcheck disable=SC1091
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate drugex

echo "=== run_id=${RUN_ID} protocol=${PROTOCOL} config=${CONFIG} ==="

CFG_ARGS=(--config "${CONFIG}")

# Overrides opcionais via env (smoke / ablação) — senão scripts leem o YAML
rnn_ft_extra=()
rnn_rl_extra=()
rnn_eval_extra=()
graph_ft_extra=()
graph_rl_extra=()
graph_eval_extra=()
[[ -n "${FT_EPOCHS:-}" ]] && rnn_ft_extra+=(--epochs "${FT_EPOCHS}")
[[ -n "${RL_EPOCHS:-}" ]] && rnn_rl_extra+=(--epochs "${RL_EPOCHS}")
[[ -n "${N_POOL:-}" ]] && rnn_eval_extra+=(--n-pool "${N_POOL}")
[[ -n "${GRAPH_FT_EPOCHS:-}" ]] && graph_ft_extra+=(--epochs "${GRAPH_FT_EPOCHS}")
[[ -n "${GRAPH_RL_EPOCHS:-}" ]] && graph_rl_extra+=(--epochs "${GRAPH_RL_EPOCHS}")
[[ -n "${N_PER_LEAD:-}" ]] && graph_eval_extra+=(--n-per-lead "${N_PER_LEAD}")
[[ -n "${BATCH:-}" ]] && graph_ft_extra+=(--batch-size "${BATCH}") && graph_rl_extra+=(--batch-size "${BATCH}")

python scripts/00_prepare_data.py --dataset "${DATASET}" --fold "${FOLD}"

# Tetos de parede (config.yaml graph.watchdog); env GRAPH_*_WALL sobrescreve.
GRAPH_PRE_WALL="${GRAPH_PRE_WALL:-180}"
GRAPH_FT_WALL="${GRAPH_FT_WALL:-900}"
GRAPH_RL_WALL="${GRAPH_RL_WALL:-720}"
GRAPH_EVAL_WALL="${GRAPH_EVAL_WALL:-960}"
GRAPH_PLOT_WALL="${GRAPH_PLOT_WALL:-60}"

run_wall() {
  local wall="$1"
  local label="$2"
  shift 2
  echo "STAGE ${label} timeout=${wall}s"
  if ! command -v timeout >/dev/null 2>&1; then
    echo "WATCHDOG: timeout(1) ausente — a correr sem teto de parede"
    "$@"
    return 0
  fi
  set +e
  timeout --foreground --signal=TERM --kill-after=20s "${wall}s" "$@"
  local rc=$?
  set -e
  if [[ $rc -eq 0 ]]; then
    return 0
  fi
  echo "WATCHDOG: ${label} rc=${rc} (124=timeout) — skip resto deste fold"
  return 1
}

run_rnn() {
  export CUDA_VISIBLE_DEVICES=""
  python scripts/01_download_pretrained.py
  python scripts/02_preprocess.py --run-id "${RUN_ID}" "${CFG_ARGS[@]}"
  python scripts/03_finetune.py --run-id "${RUN_ID}" "${CFG_ARGS[@]}" "${rnn_ft_extra[@]}"
  python scripts/04_reinforce.py --run-id "${RUN_ID}" "${CFG_ARGS[@]}" "${rnn_rl_extra[@]}"
  python scripts/05_eval_tst_fold1.py --run-id "${RUN_ID}" "${CFG_ARGS[@]}" "${rnn_eval_extra[@]}"
}

run_graph_a() {
  unset CUDA_VISIBLE_DEVICES || true
  python scripts/01b_download_pretrained_graph.py
  run_wall "${GRAPH_EVAL_WALL}" graph_eval \
    python scripts/13_eval_frag_conditioned.py \
    --run-id "${RUN_ID}" "${CFG_ARGS[@]}" --tag pretrained \
    "${graph_eval_extra[@]}" || return 0
}

run_graph_b() {
  unset CUDA_VISIBLE_DEVICES || true
  python scripts/01b_download_pretrained_graph.py
  run_wall "${GRAPH_PRE_WALL}" preprocess \
    python scripts/10_preprocess_graph.py --run-id "${RUN_ID}" "${CFG_ARGS[@]}" \
    || return 0
  run_wall "${GRAPH_FT_WALL}" graph_ft \
    python scripts/11_finetune_graph.py --run-id "${RUN_ID}" "${CFG_ARGS[@]}" "${graph_ft_extra[@]}" \
    || return 0
  run_wall "${GRAPH_RL_WALL}" graph_rl \
    python scripts/12_reinforce_graph.py --run-id "${RUN_ID}" "${CFG_ARGS[@]}" "${graph_rl_extra[@]}" \
    || return 0
  run_wall "${GRAPH_EVAL_WALL}" graph_eval \
    python scripts/13_eval_frag_conditioned.py \
    --run-id "${RUN_ID}" "${CFG_ARGS[@]}" --tag rl \
    "${graph_eval_extra[@]}" || return 0
  run_wall "${GRAPH_PLOT_WALL}" graph_plot \
    python scripts/04_plot_graph_curves.py --run-id "${RUN_ID}" "${CFG_ARGS[@]}" \
    --title "DrugEx Graph B - ${RUN_ID}" || return 0
}

case "${PROTOCOL}" in
  rnn) run_rnn ;;
  graph_a) run_graph_a ;;
  graph_b) run_graph_b ;;
  all)
    run_rnn
    run_graph_a
    run_graph_b
    ;;
  *)
    echo "protocol inválido: ${PROTOCOL} (rnn|graph_a|graph_b|all)"
    exit 1
    ;;
esac

echo "DONE run_id=${RUN_ID} protocol=${PROTOCOL}"
echo "  RNN results : results/${RUN_ID}_c1sa/ ou results/${RUN_ID}_rnn_c1sa/"
echo "  Graph A/B   : results/${RUN_ID}_graph_*_fragcond_*/"
