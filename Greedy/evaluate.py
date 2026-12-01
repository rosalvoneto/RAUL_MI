#!/usr/bin/env python3
"""
Greedy/evaluate.py — Independent Greedy-slot0 evaluation on the evolutionary
mutation action space (same env as RAUL).

What this does
--------------
For each lead SMILES in a test CSV, runs one deterministic episode that always
picks slot 0 — the successor already ranked first by joint utility inside
EvolutionaryMutationRefinementEnv. No PPO / no Random / no checkpoint.

Success criterion (default = C1+SA, identical to RAUL)
------------------------------------------------------
    LogP ∈ [2, 3]  ∧  QED ≥ 0.75  ∧  Tanimoto(lead) ≥ 0.70  ∧  SA ≤ 4.0

HOW TO CHANGE THE SUCCESS CRITERION IN THE FUTURE
-------------------------------------------------
Do NOT edit files under RAUL/ from this package if you want to keep RAUL
frozen. Prefer one of:

  1) CLI thresholds already exposed here:
       --logp_min --logp_max --qed_threshold --tanimoto_threshold --sa_max
     These are forwarded to EvolutionaryMutationRefinementEnv.__init__, which
     uses them both for binary success and for joint-utility ranking of slots.

  2) If you need a structurally different criterion (new property, different
     combination, etc.), either:
       a) extend this script to pass additional kwargs / a custom success
          callback into a local env subclass (create new files under Greedy/),
          or
       b) change / extend RAUL/env/multi_property_utility.py and the env
          (binary_success + joint_utility) — that is the single source of
          truth for the C1+SA definition used by RAUL and by this baseline.

The binary check itself lives in:
    RAUL.env.multi_property_utility.binary_success
Defaults:
    RAUL.env.multi_property_utility
    (DEFAULT_LOGP_MIN/MAX, DEFAULT_QED_THRESHOLD, DEFAULT_TANIMOTO_THRESHOLD,
     DEFAULT_SA_MAX)

Imports from RAUL/ only (read-only). Nothing under RAUL/ or Evaluation/ is
modified by this package.
"""

from __future__ import annotations

import os

os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

from rdkit import RDLogger

RDLogger.DisableLog("rdApp.*")
RDLogger.DisableLog("rdkit.*")

import argparse
import csv
import json
import statistics
import sys
import time
from pathlib import Path

import numpy as np

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from RAUL.env.evolutionary_mutation_refinement_env import EvolutionaryMutationRefinementEnv
from RAUL.env.multi_property_utility import (
    DEFAULT_LOGP_MAX,
    DEFAULT_LOGP_MIN,
    DEFAULT_QED_THRESHOLD,
    DEFAULT_SA_MAX,
    DEFAULT_TANIMOTO_THRESHOLD,
)
from RAUL.smiles_utils import getSmilesFromFile

_DEFAULT_TST = (
    _REPO_ROOT / "datasets/zinc_small/Zinc_Small_TST_fold1.csv"
)
_DEFAULT_OUT = _REPO_ROOT / "Greedy" / "results" / "zinc_small_fold1"
_DEFAULT_HORIZON = 10


def make_slot0_pick():
    """Always pick the highest-utility valid slot (index 0 among mask>0)."""

    def pick(obs, mask):
        valid = np.flatnonzero(np.asarray(mask) > 0)
        return int(valid[0]) if len(valid) else 0

    return pick


def run_episode(env: EvolutionaryMutationRefinementEnv, pick_fn) -> dict:
    t0 = time.perf_counter()
    obs, info = env.reset()
    done = False
    success = bool(info.get("success", False))
    steps = 0
    while not done:
        mask = info["action_mask"]
        action = pick_fn(obs, mask)
        obs, _r, done, _tr, info = env.step(int(action))
        steps += 1
        if info.get("success"):
            success = True
    return {
        "smiles": env.smiles_original,
        "final_smiles": env.smiles,
        "final_logp": env.logp,
        "final_qed": env.qed,
        "final_tanimoto": env.tanimoto,
        "final_sa": env.sa,
        "success": success,
        "n_steps": steps,
        "elapsed_seconds": time.perf_counter() - t0,
    }


def parse_args(argv=None):
    p = argparse.ArgumentParser(
        description="Independent Greedy-slot0 eval (evolutionary mutations, C1+SA)."
    )
    p.add_argument("--test_csv", default=str(_DEFAULT_TST))
    p.add_argument("--n_eval", type=int, default=0, help="0 = full test CSV.")
    p.add_argument("--max_steps", type=int, default=_DEFAULT_HORIZON)
    p.add_argument("--output_dir", default=str(_DEFAULT_OUT))
    p.add_argument("--logp_min", type=float, default=DEFAULT_LOGP_MIN)
    p.add_argument("--logp_max", type=float, default=DEFAULT_LOGP_MAX)
    p.add_argument("--qed_threshold", type=float, default=DEFAULT_QED_THRESHOLD)
    p.add_argument("--tanimoto_threshold", type=float, default=DEFAULT_TANIMOTO_THRESHOLD)
    p.add_argument("--sa_max", type=float, default=DEFAULT_SA_MAX)
    return p.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    out_dir = Path(args.output_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    smis = getSmilesFromFile(args.test_csv)
    if args.n_eval and args.n_eval > 0:
        smis = smis[: args.n_eval]

    pick = make_slot0_pick()
    env_kwargs = dict(
        eval_mode=True,
        max_steps=args.max_steps,
        logp_min=args.logp_min,
        logp_max=args.logp_max,
        qed_threshold=args.qed_threshold,
        tanimoto_threshold=args.tanimoto_threshold,
        sa_max=args.sa_max,
    )

    print("=" * 72)
    print("Greedy-slot0 — evolutionary mutations | independent of RAUL training")
    print("=" * 72)
    print(f"test_csv   = {args.test_csv}")
    print(f"n_eval     = {len(smis)} | max_steps = {args.max_steps}")
    print(
        f"criterion  = LogP∈[{args.logp_min},{args.logp_max}] ∧ "
        f"QED≥{args.qed_threshold} ∧ Tan≥{args.tanimoto_threshold} ∧ "
        f"SA≤{args.sa_max}"
    )
    print()

    results = []
    t0 = time.perf_counter()
    for i, smi in enumerate(smis):
        env = EvolutionaryMutationRefinementEnv(smi, **env_kwargs)
        results.append(run_episode(env, pick))
        if (i + 1) % 10 == 0 or i == len(smis) - 1:
            ok = sum(1 for r in results if r["success"])
            print(f"  [{i+1}/{len(smis)}] success so far = {ok}/{len(results)}")
    elapsed = time.perf_counter() - t0

    n = len(results)
    ok = sum(1 for r in results if r["success"])
    rate = 100.0 * ok / n if n else 0.0

    csv_path = out_dir / "greedy_results.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow([
            "smiles", "final_smiles", "final_logp", "final_qed",
            "final_tanimoto", "final_sa", "success", "n_steps", "elapsed_seconds",
        ])
        for r in results:
            w.writerow([
                r["smiles"], r["final_smiles"],
                f"{r['final_logp']:.4f}" if r["final_logp"] is not None else "",
                f"{r['final_qed']:.4f}" if r["final_qed"] is not None else "",
                f"{r['final_tanimoto']:.4f}" if r["final_tanimoto"] is not None else "",
                f"{r['final_sa']:.4f}" if r["final_sa"] is not None else "",
                r["success"], r["n_steps"], f"{r['elapsed_seconds']:.4f}",
            ])

    logp_ok = sum(
        1 for r in results
        if r["final_logp"] is not None and args.logp_min <= r["final_logp"] <= args.logp_max
    )
    qed_ok = sum(
        1 for r in results
        if r["final_qed"] is not None and r["final_qed"] >= args.qed_threshold
    )
    tan_ok = sum(
        1 for r in results
        if r["final_tanimoto"] is not None and r["final_tanimoto"] >= args.tanimoto_threshold
    )
    sa_ok = sum(
        1 for r in results
        if r["final_sa"] is not None and r["final_sa"] <= args.sa_max
    )

    lines = [
        "greedy_report.txt",
        "=" * 72,
        "Greedy-slot0 — evolutionary mutations (independent baseline)",
        f"Success: LogP∈[{args.logp_min},{args.logp_max}] ∧ QED≥{args.qed_threshold} "
        f"∧ Tan≥{args.tanimoto_threshold} ∧ SA≤{args.sa_max}",
        "=" * 72,
        "",
        f"test_csv   = {args.test_csv}",
        f"n_eval     = {n}   max_steps = {args.max_steps}",
        "",
        "SUCCESS RATE:",
        f"  Greedy-slot0 : {ok}/{n} = {rate:.2f}%",
        "",
        "FINAL PROPERTIES:",
        f"  LogP OK : {100.0 * logp_ok / n:.1f}%" if n else "  LogP OK : n/a",
        f"  QED OK  : {100.0 * qed_ok / n:.1f}%" if n else "  QED OK  : n/a",
        f"  Tan OK  : {100.0 * tan_ok / n:.1f}%" if n else "  Tan OK  : n/a",
        f"  SA OK   : {100.0 * sa_ok / n:.1f}%" if n else "  SA OK   : n/a",
        f"  steps/mol: mean={statistics.mean(r['n_steps'] for r in results):.2f}" if n else "",
        f"  wall     : {elapsed:.1f}s",
        "",
        f"CSV: {csv_path}",
        "=" * 72,
    ]
    report_path = out_dir / "greedy_report.txt"
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    meta = {
        "test_csv": args.test_csv,
        "n_eval": n,
        "max_steps": args.max_steps,
        "success": {"ok": ok, "n": n, "rate_pct": rate},
        "criterion": {
            "logp_min": args.logp_min,
            "logp_max": args.logp_max,
            "qed_threshold": args.qed_threshold,
            "tanimoto_threshold": args.tanimoto_threshold,
            "sa_max": args.sa_max,
        },
        "elapsed_seconds": elapsed,
        "csv": str(csv_path),
        "report": str(report_path),
    }
    (out_dir / "meta.json").write_text(
        json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    print()
    print("\n".join(lines))
    return meta


if __name__ == "__main__":
    main()
