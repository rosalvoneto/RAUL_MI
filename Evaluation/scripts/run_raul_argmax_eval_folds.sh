#!/usr/bin/env bash
# Run RAUL evaluate_argmax on all Zinc + Dopamine folds (skip if report exists unless FORCE=1).
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT"
PY="${RAUL_MI_PYTHON:-${ROOT}/venv/bin/python}"
if [ ! -x "$PY" ]; then PY="$(command -v python3)"; fi
[[ -x "$PY" ]] || PY=python3
FORCE="${FORCE:-0}"
LOG="${ROOT}/RAUL/results/run_argmax_eval_folds.log"
{
  echo "========================================================================"
  echo "evaluate_argmax all folds  started=$(date -Is)"
  echo "========================================================================"
} | tee "$LOG"

run_one() {
  local run_dir="$1" test_csv="$2" label="$3"
  local report="${run_dir}/eval_report_ARGMAX.txt"
  if [[ -f "$report" && "$FORCE" != "1" ]]; then
    echo "[SKIP] $label (exists $report)" | tee -a "$LOG"
    return 0
  fi
  echo "[RUN ] $label  $(date -Is)" | tee -a "$LOG"
  local t0
  t0=$(date +%s)
  "$PY" -m RAUL.evaluate_argmax \
    --run_dir "$run_dir" \
    --test_csv "$test_csv" \
    --checkpoint last \
    2>&1 | tee -a "$LOG"
  local t1
  t1=$(date +%s)
  echo "[DONE] $label elapsed=$((t1 - t0))s  $(date -Is)" | tee -a "$LOG"
}

for f in 1 2 3 4 5; do
  run_one \
    "RAUL/results/zinc_small_fold${f}" \
    "datasets/zinc_small/Zinc_Small_TST_fold${f}.csv" \
    "zinc_fold${f}"
done

for f in 1 2 3 4 5; do
  run_one \
    "RAUL/results/dopamine_fold${f}" \
    "datasets/dopamine/Dopamine_TST_fold${f}.csv" \
    "dopamine_fold${f}"
done

echo "[RUN ] compose summary CSV" | tee -a "$LOG"
"$PY" - <<'PY' 2>&1 | tee -a "$LOG"
from pathlib import Path
import re
import csv
ROOT = Path("/home/cobra/Git/RAUL_MI")
out = ROOT / "Evaluation/tables/table_argmax_ppo_vs_greedy_random.csv"
rows = []
pat = re.compile(
    r"RAUL/PPO argmax \(learned\)\s*:\s*(\d+)/(\d+)\s*=\s*([\d.]+)%.*"
    r"Ceiling Greedy-slot0\s*:\s*(\d+)/(\d+)\s*=\s*([\d.]+)%.*"
    r"Floor\s+Random \(masked\)\s*:\s*(\d+)/(\d+)\s*=\s*([\d.]+)%",
    re.S,
)
for ds, pref, n_default in [
    ("Zinc", "zinc_small", 38),
    ("Dopamine", "dopamine", 40),
]:
    for f in range(1, 6):
        p = ROOT / "RAUL/results" / f"{pref}_fold{f}" / "eval_report_ARGMAX.txt"
        if not p.exists():
            continue
        text = p.read_text(encoding="utf-8")
        m = pat.search(text)
        if not m:
            print(f"WARN parse fail {p}")
            continue
        rows.append({
            "dataset": ds,
            "fold": f,
            "n_eval": int(m.group(2)),
            "raul_argmax_ok": int(m.group(1)),
            "raul_argmax_rate": float(m.group(3)) / 100.0,
            "greedy_ok": int(m.group(4)),
            "greedy_rate": float(m.group(6)) / 100.0,
            "random_ok": int(m.group(7)),
            "random_rate": float(m.group(9)) / 100.0,
            "source": str(p.relative_to(ROOT)),
        })
out.parent.mkdir(parents=True, exist_ok=True)
with out.open("w", newline="", encoding="utf-8") as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()) if rows else [])
    if rows:
        w.writeheader()
        w.writerows(rows)
print(f"Wrote {out} n={len(rows)}")
for r in rows:
    print(f"{r['dataset']:9s} f{r['fold']}: PPO={r['raul_argmax_ok']}/{r['n_eval']} "
          f"Greedy={r['greedy_ok']}/{r['n_eval']} Random={r['random_ok']}/{r['n_eval']}")
PY

echo "finished=$(date -Is)" | tee -a "$LOG"
