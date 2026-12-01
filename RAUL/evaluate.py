"""
evaluate.py — Evaluate Masked-PPO vs Greedy-slot0 vs Random on held-out TST.

Agents share EvolutionaryMutationRefinementEnv (eval-mode):
  1. RAUL/PPO — learned policy (masked argmax).
  2. Greedy-slot0 — always pick best immediate-utility slot.
  3. Random — uniform over valid (masked) actions.

Success: LogP ∈ [2, 3] ∧ QED ≥ 0.75 ∧ Tanimoto ≥ 0.70 ∧ SA ≤ 4.0
"""

from __future__ import annotations

import os

os.environ["CUDA_VISIBLE_DEVICES"] = ""

from rdkit import RDLogger

RDLogger.DisableLog("rdApp.*")

import argparse
import csv
import json
import statistics
import sys
import time
from pathlib import Path

import numpy as np
import torch
from tianshou.data import Batch

# Match MolecularRefinementEnv: mute rdApp valence/kekulize/deprecation spam on stderr
RDLogger.DisableLog("rdApp.*")
RDLogger.DisableLog("rdkit.*")

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from RAUL.env.evolutionary_mutation_refinement_env import EvolutionaryMutationRefinementEnv
from RAUL.smiles_utils import getSmilesFromFile
from RAUL.train import build_policy

_DEFAULT_TST = (
    _REPO_ROOT / "datasets/zinc_small/Zinc_Small_TST_fold1.csv"
)
_DEFAULT_RUN = _REPO_ROOT / "RAUL" / "results" / "zinc_small_fold1"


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


def make_policy_pick(policy):
    @torch.no_grad()
    def pick(obs, mask):
        batch = Batch(
            obs=np.asarray(obs, dtype=np.float32)[None, :],
            info=Batch(action_mask=np.asarray(mask, dtype=np.float32)[None, :]),
        )
        out = policy(batch)
        return int(np.asarray(out.act).reshape(-1)[0])
    return pick


def make_slot0_pick():
    def pick(obs, mask):
        valid = np.flatnonzero(np.asarray(mask) > 0)
        return int(valid[0]) if len(valid) else 0
    return pick


def make_random_pick(seed):
    rng = np.random.default_rng(seed)
    def pick(obs, mask):
        valid = np.flatnonzero(np.asarray(mask) > 0)
        return int(rng.choice(valid)) if len(valid) else 0
    return pick


def _rate(results):
    n = len(results)
    ok = sum(1 for r in results if r["success"])
    return ok, n, (100.0 * ok / n if n else 0.0)


def _pct(results, pred):
    n = len(results)
    ok = sum(1 for r in results if pred(r))
    return ok, (100.0 * ok / n if n else 0.0)


def parse_args(argv=None):
    p = argparse.ArgumentParser(description="Evaluate RAUL/PPO vs Greedy/Random.")
    p.add_argument("--run_dir", default=str(_DEFAULT_RUN))
    p.add_argument("--test_csv", default=str(_DEFAULT_TST))
    p.add_argument("--n_eval", type=int, default=0, help="0 = full TST.")
    p.add_argument(
        "--policy_file",
        default="",
        help="Explicit .pth override (wins over --checkpoint).",
    )
    p.add_argument(
        "--checkpoint",
        choices=["last", "best"],
        default="last",
        help="Which policy to evaluate when --policy_file is unset. Default: last.",
    )
    p.add_argument("--seed", type=int, default=123)
    p.add_argument("--output_dir", default="")
    p.add_argument(
        "--tag",
        default="",
        help="Suffix for output files (default = --checkpoint uppercased).",
    )
    p.add_argument(
        "--use_action_mask",
        action=argparse.BooleanOptionalAction,
        default=None,
        help=(
            "Eval mask override. Default: read meta.json use_action_mask; "
            "if missing, True. --no-use_action_mask forces NoMask."
        ),
    )
    return p.parse_args(argv)


def resolve_policy_path(run_dir: Path, meta: dict, policy_file: str, checkpoint: str) -> Path:
    if policy_file:
        path = Path(policy_file)
        if not path.is_file():
            raise SystemExit(f"Policy not found: {path}")
        return path.resolve()

    last_path = run_dir / "last_policy.pth"
    best_meta = Path(meta.get("best_policy_path", ""))
    best_path = best_meta if best_meta.is_file() else (run_dir / "best_policy.pth")

    if checkpoint == "last":
        if last_path.is_file():
            return last_path.resolve()
        if best_path.is_file():
            print(f"WARNING: last missing; fallback to best: {best_path}")
            return best_path.resolve()
        raise SystemExit(f"No policy in {run_dir}")

    if best_path.is_file():
        return best_path.resolve()
    if last_path.is_file():
        print(f"WARNING: best missing; fallback to last: {last_path}")
        return last_path.resolve()
    raise SystemExit(f"No policy in {run_dir}")


def resolve_use_action_mask(args, meta: dict) -> bool:
    if args.use_action_mask is not None:
        return bool(args.use_action_mask)
    if "use_action_mask" in meta:
        return bool(meta["use_action_mask"])
    return True


def main(argv=None):
    args = parse_args(argv)
    run_dir = Path(args.run_dir).resolve()
    out_dir = Path(args.output_dir).resolve() if args.output_dir else run_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    meta = json.loads((run_dir / "meta.json").read_text(encoding="utf-8"))
    policy_file = resolve_policy_path(run_dir, meta, args.policy_file, args.checkpoint)
    tag = (args.tag or args.checkpoint).upper()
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

    print("=" * 72)
    print("RAUL — PPO vs Greedy(slot0) vs Random | multi-property success")
    print("=" * 72)
    print(f"checkpoint = {args.checkpoint} | tag = {tag}")
    print(f"use_action_mask = {use_action_mask} ({mask_tag})")
    print(f"policy   = {policy_file}")
    print(f"test_csv = {args.test_csv} | n_eval = {len(smis)} | max_steps = {max_steps}")
    print()

    agents = {
        "RAUL_PPO": make_policy_pick(policy),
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
        print(f"{name:14s} success: {ok}/{n} = {rate:.2f}%  ({time.perf_counter()-t0:.1f}s)")

    csv_path = out_dir / f"eval_results_{tag}.csv"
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

    ppo_ok, n, ppo_rate = _rate(results["RAUL_PPO"])
    grd_ok, _, grd_rate = _rate(results["GREEDY_slot0"])
    rnd_ok, _, rnd_rate = _rate(results["RANDOM"])
    gap = ppo_rate - rnd_rate
    ceil_gap = grd_rate - ppo_rate
    frac_ceiling = (ppo_rate / grd_rate * 100.0) if grd_rate > 0 else 0.0

    logp_ok = _pct(results["RAUL_PPO"], lambda r: r["final_logp"] is not None and 2.0 <= r["final_logp"] <= 3.0)
    qed_ok = _pct(results["RAUL_PPO"], lambda r: r["final_qed"] is not None and r["final_qed"] >= 0.75)
    tan_ok = _pct(results["RAUL_PPO"], lambda r: r["final_tanimoto"] is not None and r["final_tanimoto"] >= 0.70)
    sa_ok = _pct(results["RAUL_PPO"], lambda r: r["final_sa"] is not None and r["final_sa"] <= 4.0)

    lines = [
        f"eval_report_{tag}.txt",
        "=" * 72,
        "RAUL — Masked-PPO × evolutionary mutations × multi-property",
        f"Checkpoint: {tag} ({args.checkpoint})",
        f"use_action_mask: {use_action_mask} ({mask_tag})",
        "Success: LogP∈[2,3] ∧ QED≥0.75 ∧ Tan≥0.70 ∧ SA≤4.0",
        "=" * 72,
        "",
        f"policy_file = {policy_file}",
        f"test_csv    = {args.test_csv}",
        f"n_eval      = {n}   max_steps = {max_steps}   MAX_ACTIONS = {meta['max_actions']}",
        "",
        "SUCCESS RATE (held-out TST):",
        f"  RAUL/PPO (learned)         : {ppo_ok}/{n} = {ppo_rate:.2f}%",
        f"  Ceiling Greedy-slot0       : {grd_ok}/{n} = {grd_rate:.2f}%",
        f"  Floor   Random (masked)    : {rnd_ok}/{n} = {rnd_rate:.2f}%",
        "",
        f"  PPO − Random : {gap:+.2f} pp",
        f"  Ceiling − PPO: {ceil_gap:+.2f} pp",
        f"  PPO / Ceiling: {frac_ceiling:.1f}%",
        "",
        "FINAL PROPERTIES — RAUL/PPO:",
        f"  LogP OK : {logp_ok[1]:.1f}%",
        f"  QED OK  : {qed_ok[1]:.1f}%",
        f"  Tan OK  : {tan_ok[1]:.1f}%",
        f"  SA OK   : {sa_ok[1]:.1f}%",
        f"  steps/mol: mean={statistics.mean(r['n_steps'] for r in results['RAUL_PPO']):.2f}",
        "",
        "=" * 72,
    ]
    report_path = out_dir / f"eval_report_{tag}.txt"
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    if tag == "LAST":
        (out_dir / "eval_results.csv").write_text(csv_path.read_text(encoding="utf-8"), encoding="utf-8")
        (out_dir / "eval_report.txt").write_text(report_path.read_text(encoding="utf-8"), encoding="utf-8")

    print()
    print(f"CSV:    {csv_path}")
    print(f"Report: {report_path}")
    print()
    print(report_path.read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
