"""
evaluate_argmax.py — Same protocol as evaluate.py, but RAUL/PPO uses explicit
argmax over masked actor logits (not dist.sample via policy.forward).

Does not modify train.py / evaluate.py / masked_ppo_policy.py.
Outputs only eval_results_ARGMAX.csv and eval_report_ARGMAX.txt.
"""

from __future__ import annotations

import os

os.environ["CUDA_VISIBLE_DEVICES"] = ""

from rdkit import RDLogger

RDLogger.DisableLog("rdApp.*")
RDLogger.DisableLog("rdkit.*")

import csv
import json
import statistics
import sys
import time
from pathlib import Path

import numpy as np
import torch

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from RAUL.env.evolutionary_mutation_refinement_env import EvolutionaryMutationRefinementEnv
from RAUL.evaluate import (
    _pct,
    _rate,
    make_random_pick,
    make_slot0_pick,
    parse_args,
    resolve_policy_path,
    resolve_use_action_mask,
    run_episode,
)
from RAUL.models.action_masking import apply_logits_action_mask
from RAUL.smiles_utils import getSmilesFromFile
from RAUL.train import build_policy

_AGENT = "RAUL_PPO_ARGMAX"


def make_policy_pick_argmax(policy):
    """Argmax of masked actor logits — independent of deterministic_eval / RNG."""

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


def main(argv=None):
    args = parse_args(argv)
    run_dir = Path(args.run_dir).resolve()
    out_dir = Path(args.output_dir).resolve() if args.output_dir else run_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    meta = json.loads((run_dir / "meta.json").read_text(encoding="utf-8"))
    policy_file = resolve_policy_path(run_dir, meta, args.policy_file, args.checkpoint)
    use_action_mask = resolve_use_action_mask(args, meta)
    mask_tag = "Masked" if use_action_mask else "NoMask"
    ckpt_tag = (args.tag or args.checkpoint).upper()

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

    print("=" * 72)
    print("RAUL — PPO(argmax) vs Greedy(slot0) vs Random | multi-property success")
    print("=" * 72)
    print(f"checkpoint = {args.checkpoint} | report_tag = ARGMAX (ckpt={ckpt_tag})")
    print(f"use_action_mask = {use_action_mask} ({mask_tag})")
    print(f"policy   = {policy_file}")
    print(f"test_csv = {args.test_csv} | n_eval = {len(smis)} | max_steps = {max_steps}")
    print()

    agents = {
        _AGENT: make_policy_pick_argmax(policy),
        "GREEDY_slot0": make_slot0_pick(),
        "RANDOM": make_random_pick(args.seed),
    }

    results = {name: [] for name in agents}
    for name, pick in agents.items():
        t0 = time.perf_counter()
        for smi in smis:
            env = EvolutionaryMutationRefinementEnv(smi, eval_mode=True, max_steps=max_steps)
            results[name].append(run_episode(env, pick))
        ok, n, rate = _rate(results[name])
        print(f"{name:18s} success: {ok}/{n} = {rate:.2f}%  ({time.perf_counter()-t0:.1f}s)")

    csv_path = out_dir / "eval_results_ARGMAX.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["agent", "smiles", "final_smiles", "final_logp", "final_qed",
                    "final_tanimoto", "final_sa", "success", "n_steps", "elapsed_seconds"])
        for name, rs in results.items():
            for r in rs:
                w.writerow([
                    name, r["smiles"], r["final_smiles"],
                    f"{r['final_logp']:.4f}" if r["final_logp"] is not None else "",
                    f"{r['final_qed']:.4f}" if r["final_qed"] is not None else "",
                    f"{r['final_tanimoto']:.4f}" if r["final_tanimoto"] is not None else "",
                    f"{r['final_sa']:.4f}" if r["final_sa"] is not None else "",
                    r["success"], r["n_steps"], f"{r['elapsed_seconds']:.4f}",
                ])

    ppo_ok, n, ppo_rate = _rate(results[_AGENT])
    grd_ok, _, grd_rate = _rate(results["GREEDY_slot0"])
    rnd_ok, _, rnd_rate = _rate(results["RANDOM"])
    gap = ppo_rate - rnd_rate
    ceil_gap = grd_rate - ppo_rate
    frac_ceiling = (ppo_rate / grd_rate * 100.0) if grd_rate > 0 else 0.0

    logp_ok = _pct(results[_AGENT], lambda r: r["final_logp"] is not None and 2.0 <= r["final_logp"] <= 3.0)
    qed_ok = _pct(results[_AGENT], lambda r: r["final_qed"] is not None and r["final_qed"] >= 0.75)
    tan_ok = _pct(results[_AGENT], lambda r: r["final_tanimoto"] is not None and r["final_tanimoto"] >= 0.70)
    sa_ok = _pct(results[_AGENT], lambda r: r["final_sa"] is not None and r["final_sa"] <= 4.0)

    lines = [
        "eval_report_ARGMAX.txt",
        "=" * 72,
        "RAUL — Masked-PPO (explicit argmax) × evolutionary mutations × multi-property",
        f"Checkpoint: {ckpt_tag} ({args.checkpoint}) | pick = actor logits argmax (masked)",
        f"use_action_mask: {use_action_mask} ({mask_tag})",
        "Success: LogP∈[2,3] ∧ QED≥0.75 ∧ Tan≥0.70 ∧ SA≤4.0",
        "=" * 72,
        "",
        f"policy_file = {policy_file}",
        f"test_csv    = {args.test_csv}",
        f"n_eval      = {n}   max_steps = {max_steps}   MAX_ACTIONS = {meta['max_actions']}",
        "",
        "SUCCESS RATE (held-out TST):",
        f"  RAUL/PPO argmax (learned)  : {ppo_ok}/{n} = {ppo_rate:.2f}%",
        f"  Ceiling Greedy-slot0       : {grd_ok}/{n} = {grd_rate:.2f}%",
        f"  Floor   Random (masked)    : {rnd_ok}/{n} = {rnd_rate:.2f}%",
        "",
        f"  PPO − Random : {gap:+.2f} pp",
        f"  Ceiling − PPO: {ceil_gap:+.2f} pp",
        f"  PPO / Ceiling: {frac_ceiling:.1f}%",
        "",
        "FINAL PROPERTIES — RAUL/PPO argmax:",
        f"  LogP OK : {logp_ok[1]:.1f}%",
        f"  QED OK  : {qed_ok[1]:.1f}%",
        f"  Tan OK  : {tan_ok[1]:.1f}%",
        f"  SA OK   : {sa_ok[1]:.1f}%",
        f"  steps/mol: mean={statistics.mean(r['n_steps'] for r in results[_AGENT]):.2f}",
        "",
        "=" * 72,
    ]
    report_path = out_dir / "eval_report_ARGMAX.txt"
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    print()
    print(f"CSV:    {csv_path}")
    print(f"Report: {report_path}")
    print()
    print(report_path.read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
