"""RAUL argmax-only evaluator for clean-room reproduction (no Random, no Greedy).

Writes under --output_dir only. Does not modify canonical RAUL/results.
"""

from __future__ import annotations

import os

os.environ["CUDA_VISIBLE_DEVICES"] = ""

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
import torch

_REPO_ROOT = Path(__file__).resolve().parents[3]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from RAUL.env.evolutionary_mutation_refinement_env import EvolutionaryMutationRefinementEnv
from RAUL.evaluate import _pct, _rate, resolve_policy_path, resolve_use_action_mask, run_episode
from RAUL.models.action_masking import apply_logits_action_mask
from RAUL.smiles_utils import getSmilesFromFile
from RAUL.train import build_policy

_AGENT = "RAUL_PPO_ARGMAX"


def make_policy_pick_argmax(policy):
    @torch.no_grad()
    def pick(obs, mask):
        obs_t = torch.as_tensor(np.asarray(obs, dtype=np.float32)[None, :])
        logits, _ = policy.actor(obs_t)
        logits = apply_logits_action_mask(
            logits,
            np.asarray(mask, dtype=np.float32)[None, :],
            use_action_mask=bool(getattr(policy, "use_action_mask", True)),
        )
        act = logits.argmax(dim=-1)
        return int(np.asarray(act).reshape(-1)[0])

    return pick


def parse_args(argv=None):
    p = argparse.ArgumentParser(description="RAUL argmax-only evaluation (no Random).")
    p.add_argument("--run_dir", required=True)
    p.add_argument("--test_csv", required=True)
    p.add_argument("--output_dir", required=True)
    p.add_argument("--policy_file", default="")
    p.add_argument("--checkpoint", choices=["last", "best"], default="last")
    p.add_argument("--n_eval", type=int, default=0)
    p.add_argument(
        "--use_action_mask",
        action=argparse.BooleanOptionalAction,
        default=None,
    )
    return p.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    run_dir = Path(args.run_dir).resolve()
    out_dir = Path(args.output_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    if not str(out_dir).startswith(str(_REPO_ROOT)):
        raise SystemExit(f"Refusing output outside RAUL_MI: {out_dir}")

    meta = json.loads((run_dir / "meta.json").read_text(encoding="utf-8"))
    policy_file = resolve_policy_path(run_dir, meta, args.policy_file, args.checkpoint)
    use_action_mask = resolve_use_action_mask(args, meta)
    mask_tag = "Masked" if use_action_mask else "NoMask"

    device = "cpu"
    policy = build_policy(
        meta["hidden_sizes"],
        3e-4,
        0.01,
        device,
        gamma=meta.get("gamma", 0.9),
        use_action_mask=use_action_mask,
    )
    policy.load_state_dict(torch.load(str(policy_file), map_location=device))
    policy.eval()

    smis = getSmilesFromFile(args.test_csv)
    if args.n_eval and args.n_eval > 0:
        smis = smis[: args.n_eval]

    max_steps = int(meta["max_steps"])
    pick = make_policy_pick_argmax(policy)

    print("=" * 72)
    print("RAUL — PPO argmax only (Random/Greedy omitted)")
    print("=" * 72)
    print(f"policy   = {policy_file}")
    print(f"test_csv = {args.test_csv} | n_eval = {len(smis)} | max_steps = {max_steps}")
    print(f"use_action_mask = {use_action_mask} ({mask_tag})")
    print(f"output   = {out_dir}")
    print()

    t0 = time.perf_counter()
    results = []
    for smi in smis:
        env = EvolutionaryMutationRefinementEnv(smi, eval_mode=True, max_steps=max_steps)
        results.append(run_episode(env, pick))
    ok, n, rate = _rate(results)
    elapsed = time.perf_counter() - t0
    print(f"{_AGENT:18s} success: {ok}/{n} = {rate:.2f}%  ({elapsed:.1f}s)")

    csv_path = out_dir / "eval_results_RAUL_ARGMAX.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "agent",
                "smiles",
                "final_smiles",
                "final_logp",
                "final_qed",
                "final_tanimoto",
                "final_sa",
                "success",
                "n_steps",
                "elapsed_seconds",
            ]
        )
        for r in results:
            w.writerow(
                [
                    _AGENT,
                    r["smiles"],
                    r["final_smiles"],
                    f"{r['final_logp']:.4f}" if r["final_logp"] is not None else "",
                    f"{r['final_qed']:.4f}" if r["final_qed"] is not None else "",
                    f"{r['final_tanimoto']:.4f}" if r["final_tanimoto"] is not None else "",
                    f"{r['final_sa']:.4f}" if r["final_sa"] is not None else "",
                    r["success"],
                    r["n_steps"],
                    f"{r['elapsed_seconds']:.4f}",
                ]
            )

    logp_ok = _pct(results, lambda r: r["final_logp"] is not None and 2.0 <= r["final_logp"] <= 3.0)
    qed_ok = _pct(results, lambda r: r["final_qed"] is not None and r["final_qed"] >= 0.75)
    tan_ok = _pct(results, lambda r: r["final_tanimoto"] is not None and r["final_tanimoto"] >= 0.70)
    sa_ok = _pct(results, lambda r: r["final_sa"] is not None and r["final_sa"] <= 4.0)

    lines = [
        "eval_report_RAUL_ARGMAX.txt",
        "=" * 72,
        "RAUL — Masked-PPO (explicit argmax) — reproduction (no Random)",
        f"use_action_mask: {use_action_mask} ({mask_tag})",
        "Success: LogP∈[2,3] ∧ QED≥0.75 ∧ Tan≥0.70 ∧ SA≤4.0",
        "=" * 72,
        "",
        f"policy_file = {policy_file}",
        f"test_csv    = {args.test_csv}",
        f"n_eval      = {n}   max_steps = {max_steps}",
        "",
        "SUCCESS RATE (held-out TST):",
        f"  RAUL/PPO argmax (learned)  : {ok}/{n} = {rate:.2f}%",
        "",
        "FINAL PROPERTIES — RAUL/PPO argmax:",
        f"  LogP OK : {logp_ok[1]:.1f}%",
        f"  QED OK  : {qed_ok[1]:.1f}%",
        f"  Tan OK  : {tan_ok[1]:.1f}%",
        f"  SA OK   : {sa_ok[1]:.1f}%",
        f"  steps/mol: mean={statistics.mean(r['n_steps'] for r in results):.2f}",
        f"  wall_seconds: {elapsed:.1f}",
        "",
        "=" * 72,
    ]
    report_path = out_dir / "eval_report_RAUL_ARGMAX.txt"
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    summary = {
        "agent": _AGENT,
        "success": ok,
        "n": n,
        "rate": rate,
        "wall_seconds": elapsed,
        "policy_file": str(policy_file),
        "test_csv": args.test_csv,
        "output_dir": str(out_dir),
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print()
    print(report_path.read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
