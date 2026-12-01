"""
stochastic_sampler.py — Temperature-based stochastic generation for a trained
RAUL policy (Masked-PPO over evolutionary mutations, multi-property objective).

For each seed molecule in the test set, runs N independent stochastic rollouts:
  1. actor logits (same policy loading as the deterministic evaluator);
  2. feasibility mask applied to logits (apply_logits_action_mask);
  3. temperature scaling: probs = softmax(masked_logits / temperature);
  4. sampling via Categorical/multinomial (NOT argmax);
  5. termination handled by the environment (success / horizon / no successors).

The final SMILES of each rollout is collected into {seed: [N SMILES]} and written
to a raw-candidates CSV. Method-agnostic metrics (success, validity, uniqueness,
novelty, internal diversity) are computed separately by the shared evaluation
module, so this file has NO dependency outside the RAUL/ package.

Built-in sanity check (always computed, using RAUL's own success criterion):
  - agreement: fraction of the N rollouts whose final SMILES == the argmax
    (deterministic) rollout final SMILES;
  - analogs_with_success (argmax): number of seeds whose argmax rollout meets
    the full multi-property criterion.
With a very low temperature (e.g. 0.01) agreement should approach 1.0 and the
argmax success count should match the validated deterministic evaluation.

CPU-only (CUDA disabled), consistent with the rest of RAUL.
"""

from __future__ import annotations

import os

os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

from rdkit import RDLogger

RDLogger.DisableLog("rdApp.*")

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

torch.set_num_threads(1)

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from RAUL.env.evolutionary_mutation_refinement_env import (
    EvolutionaryMutationRefinementEnv,
)
from RAUL.env.multi_property_utility import (
    DEFAULT_LOGP_MAX,
    DEFAULT_LOGP_MIN,
    DEFAULT_QED_THRESHOLD,
    DEFAULT_SA_MAX,
    DEFAULT_TANIMOTO_THRESHOLD,
    binary_success,
)
from RAUL.env.sa_score import calculate_sa
from RAUL.evaluate import resolve_policy_path, resolve_use_action_mask
from RAUL.models.action_masking import apply_logits_action_mask
from RAUL.smiles_utils import (
    canonical_smiles,
    getSmilesFromFile,
    get_morgan_fingerprint,
    mol_logp_qed,
    tanimoto_to_lead,
)
from RAUL.train import build_policy

_DEFAULT_RUN = _REPO_ROOT / "RAUL" / "results" / "zinc_small_fold1"
_DEFAULT_TST = (
    _REPO_ROOT / "datasets/zinc_small/Zinc_Small_TST_fold1.csv"
)
_DEFAULT_TRN = (
    _REPO_ROOT / "datasets/zinc_small/Zinc_Small_TRN_fold1.csv"
)
_DEFAULT_OUT = _REPO_ROOT / "RAUL" / "results" / "zinc_small_fold1_temperature"


def _masked_logits(policy, obs, mask, use_action_mask: bool) -> torch.Tensor:
    obs_t = torch.as_tensor(np.asarray(obs, dtype=np.float32)[None, :])
    logits, _ = policy.actor(obs_t)
    return apply_logits_action_mask(logits, mask, use_action_mask=use_action_mask)


@torch.no_grad()
def rollout_stochastic(
    env, policy, temperature, use_action_mask, generator
) -> tuple[str, int]:
    """One temperature-sampled rollout. Returns (final_smiles, n_steps)."""
    obs, info = env.reset()
    done = False
    n_steps = 0
    while not done:
        mask = info["action_mask"]
        masked = _masked_logits(policy, obs, mask, use_action_mask)
        scaled = masked / max(temperature, 1e-8)
        probs = torch.softmax(scaled, dim=-1)
        action = int(torch.multinomial(probs[0], num_samples=1, generator=generator).item())
        obs, _r, done, _tr, info = env.step(action)
        n_steps += 1
    return env.smiles, n_steps


@torch.no_grad()
def rollout_argmax(env, policy, use_action_mask: bool) -> tuple[str, int]:
    """Deterministic rollout (argmax of masked logits). Returns (final_smiles, n_steps)."""
    obs, info = env.reset()
    done = False
    n_steps = 0
    while not done:
        mask = info["action_mask"]
        masked = _masked_logits(policy, obs, mask, use_action_mask)
        action = int(torch.argmax(masked[0]).item())
        obs, _r, done, _tr, info = env.step(action)
        n_steps += 1
    return env.smiles, n_steps


def _is_success(smiles: str, lead_fp) -> bool:
    """Full multi-property criterion on a final SMILES (RAUL's own thresholds)."""
    logp, qed = mol_logp_qed(smiles)
    tan = tanimoto_to_lead(smiles, lead_fp)
    sa = calculate_sa(smiles)
    return binary_success(
        logp, qed, tan, sa,
        logp_min=DEFAULT_LOGP_MIN, logp_max=DEFAULT_LOGP_MAX,
        qed_threshold=DEFAULT_QED_THRESHOLD,
        tanimoto_threshold=DEFAULT_TANIMOTO_THRESHOLD,
        sa_max=DEFAULT_SA_MAX,
    )


def parse_args(argv=None):
    p = argparse.ArgumentParser(
        description="RAUL temperature-based stochastic generation."
    )
    p.add_argument(
        "--checkpoint_path",
        default=str(_DEFAULT_RUN / "best_policy.pth"),
        help="Explicit .pth path (default: validated fold1 best_policy).",
    )
    p.add_argument("--run_dir", default=str(_DEFAULT_RUN),
                   help="Directory holding meta.json.")
    p.add_argument("--test_csv", default=str(_DEFAULT_TST))
    p.add_argument("--train_csv", default=str(_DEFAULT_TRN),
                   help="TRN for downstream novelty checks (recorded in output).")
    p.add_argument("--n_samples", type=int, default=32)
    p.add_argument("--temperature", type=float, default=1.0)
    p.add_argument("--horizon", type=int, default=0,
                   help="0 = use max_steps from meta.json (validated protocol).")
    p.add_argument("--n_eval", type=int, default=0, help="0 = full TST.")
    p.add_argument("--seed", type=int, default=12345)
    p.add_argument("--output_dir", default=str(_DEFAULT_OUT))
    p.add_argument(
        "--use_action_mask",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Mask override; default reads meta.json (else True).",
    )
    return p.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    run_dir = Path(args.run_dir).resolve()
    out_dir = Path(args.output_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    meta = json.loads((run_dir / "meta.json").read_text(encoding="utf-8"))
    policy_file = resolve_policy_path(run_dir, meta, args.checkpoint_path, "best")
    use_action_mask = resolve_use_action_mask(args, meta)
    mask_tag = "Masked" if use_action_mask else "NoMask"
    horizon = args.horizon if args.horizon > 0 else int(meta["max_steps"])

    device = "cpu"
    policy = build_policy(
        meta["hidden_sizes"], 3e-4, 0.01, device,
        gamma=meta.get("gamma", 0.9), use_action_mask=use_action_mask,
    )
    policy.load_state_dict(torch.load(str(policy_file), map_location=device))
    policy.eval()

    test_smis = getSmilesFromFile(args.test_csv)
    if args.n_eval and args.n_eval > 0:
        test_smis = test_smis[: args.n_eval]

    tag = f"T{args.temperature:g}_N{args.n_samples}"
    print("=" * 72)
    print("RAUL — Temperature-based stochastic generation (multi-property)")
    print("=" * 72)
    print(f"policy       = {policy_file}")
    print(f"mask         = {use_action_mask} ({mask_tag})")
    print(f"test_csv     = {args.test_csv} | n_test = {len(test_smis)}")
    print(f"n_samples    = {args.n_samples} | temperature = {args.temperature} "
          f"| horizon = {horizon} | seed = {args.seed}")
    print()

    generated: dict[str, list[tuple[str, int]]] = {}
    agreement_rows = []
    argmax_success = 0

    t0 = time.perf_counter()
    for idx, seed_smi in enumerate(test_smis):
        lead_fp = get_morgan_fingerprint(seed_smi, radius=2, n_bits=2048)

        env_a = EvolutionaryMutationRefinementEnv(seed_smi, eval_mode=True, max_steps=horizon)
        argmax_smi, _argmax_n_steps = rollout_argmax(env_a, policy, use_action_mask)
        argmax_ok = _is_success(argmax_smi, lead_fp)
        argmax_success += int(argmax_ok)

        finals: list[tuple[str, int]] = []
        for j in range(args.n_samples):
            gen = torch.Generator()
            gen.manual_seed(args.seed + idx * args.n_samples + j)
            env_s = EvolutionaryMutationRefinementEnv(
                seed_smi, eval_mode=True, max_steps=horizon
            )
            finals.append(
                rollout_stochastic(env_s, policy, args.temperature, use_action_mask, gen)
            )
        generated[seed_smi] = finals

        n_match = sum(1 for f, _n in finals if f == argmax_smi)
        agreement_rows.append({
            "seed_smiles": seed_smi,
            "argmax_final_smiles": argmax_smi,
            "argmax_success": bool(argmax_ok),
            "n_match_argmax": n_match,
            "agreement": n_match / args.n_samples if args.n_samples else float("nan"),
        })
        if (idx + 1) % 5 == 0 or idx == len(test_smis) - 1:
            partial = np.mean([r["agreement"] for r in agreement_rows])
            print(f"  [{idx+1}/{len(test_smis)}] agreement parcial={partial:.3f}")
    elapsed = time.perf_counter() - t0

    raw_rows = []
    for seed_smi, finals in generated.items():
        for j, (f, n_steps) in enumerate(finals):
            raw_rows.append({
                "seed_smiles": seed_smi,
                "rollout": j,
                "final_smiles": f,
                "n_steps": int(n_steps),
            })
    raw_path = out_dir / f"raw_candidates_{tag}.csv"
    pd.DataFrame(raw_rows).to_csv(raw_path, index=False)

    agreement_df = pd.DataFrame(agreement_rows)
    agreement_path = out_dir / f"argmax_agreement_{tag}.csv"
    agreement_df.to_csv(agreement_path, index=False)
    mean_agreement = float(agreement_df["agreement"].mean())

    summary = {
        "tag": tag,
        "policy_file": str(policy_file),
        "use_action_mask": use_action_mask,
        "temperature": args.temperature,
        "n_samples": args.n_samples,
        "horizon": horizon,
        "seed": args.seed,
        "n_test": len(test_smis),
        "train_csv": args.train_csv,
        "elapsed_seconds": elapsed,
        "sanity": {
            "mean_agreement_with_argmax": mean_agreement,
            "argmax_analogs_with_success": argmax_success,
        },
        "raw_candidates_csv": str(raw_path),
    }
    summary_path = out_dir / f"summary_{tag}.json"
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False),
                            encoding="utf-8")

    print()
    print("-" * 72)
    print(f"elapsed = {elapsed:.1f}s")
    print(f"mean agreement with argmax   = {mean_agreement:.4f}")
    print(f"analogs_with_success (argmax) = {argmax_success}/{len(test_smis)}")
    print(f"raw candidates CSV = {raw_path}")
    print("Compute the 5 generation metrics with:")
    print(f"  python -m Evaluation.shared_generation_metrics \\")
    print(f"    --candidates_csv {raw_path} \\")
    print(f"    --train_csv {args.train_csv} \\")
    print(f"    --output_dir {out_dir} --output_prefix metrics_{tag}")
    return summary


if __name__ == "__main__":
    main()
