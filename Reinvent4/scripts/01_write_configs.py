#!/usr/bin/env python
"""Gera TOMLs de treino/eval apontando para priors em REINVENT_INSTALL."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_ROOT))

from src.paths import (
    DEFAULT_DEVICE,
    DEFAULT_PRIOR,
    MODELS_DIR,
    RESULTS_DIR,
    LOGS_DIR,
    CONFIGS_DIR,
    add_run_id_arg,
    get_run_paths,
)
from src.toml_templates import write_eval_toml, write_train_toml


def main() -> None:
    ap = argparse.ArgumentParser()
    add_run_id_arg(ap)
    ap.add_argument("--device", type=str, default=DEFAULT_DEVICE)
    ap.add_argument("--prior", type=Path, default=DEFAULT_PRIOR)
    ap.add_argument("--batch-size", type=int, default=2, help="Amostras por seed Mol2Mol")
    ap.add_argument("--max-steps", type=int, default=50)
    ap.add_argument("--min-steps", type=int, default=5)
    ap.add_argument("--num-smiles", type=int, default=32, help="Amostras por lead na eval")
    ap.add_argument(
        "--agent",
        type=Path,
        default=None,
        help="Checkpoint para eval (default: models/<run_id>_mol2mol_RL.chkpt)",
    )
    args = ap.parse_args()

    if not args.prior.is_file():
        raise SystemExit(
            f"Prior não encontrado: {args.prior}\n"
            "Defina REINVENT_INSTALL ou --prior apontando para mol2mol_*.prior"
        )

    rp = get_run_paths(args.run_id)
    for d in (CONFIGS_DIR, MODELS_DIR, RESULTS_DIR, LOGS_DIR, rp.results_dir):
        d.mkdir(parents=True, exist_ok=True)

    if not rp.trn_seeds_smi.is_file():
        raise SystemExit(f"Falta {rp.trn_seeds_smi} — rode scripts/00_prepare_data.py")
    if not rp.tst_smi.is_file():
        raise SystemExit(f"Falta {rp.tst_smi} — rode scripts/00_prepare_data.py")

    write_train_toml(
        rp.train_toml,
        prior_file=args.prior.resolve(),
        agent_file=args.prior.resolve(),
        smiles_file=rp.trn_seeds_smi.resolve(),
        chkpt_file=rp.agent_chkpt.resolve(),
        summary_csv_prefix=rp.train_summary_prefix.resolve(),
        tb_logdir=rp.tb_logdir.resolve(),
        json_out=rp.train_json.resolve(),
        device=args.device,
        batch_size=args.batch_size,
        max_steps=args.max_steps,
        min_steps=args.min_steps,
    )

    model = (args.agent or rp.agent_chkpt).resolve()
    write_eval_toml(
        rp.eval_toml,
        model_file=model,
        smiles_file=rp.tst_smi.resolve(),
        output_file=rp.eval_csv.resolve(),
        json_out=rp.eval_json.resolve(),
        device=args.device,
        num_smiles=args.num_smiles,
    )

    n_seeds = sum(1 for _ in rp.trn_seeds_smi.open() if _.strip())
    eff = n_seeds * args.batch_size
    print(f"Wrote {rp.train_toml}")
    print(f"Wrote {rp.eval_toml}")
    print(f"device={args.device} prior={args.prior}")
    print(f"n_seeds={n_seeds} batch_size={args.batch_size} → ~{eff} seqs/RL step")
    print(f"max_steps={args.max_steps} num_smiles_eval={args.num_smiles}")


if __name__ == "__main__":
    main()
