#!/usr/bin/env python3
"""Exporta CSVs seed_smiles/final_smiles e roda shared_generation_metrics
para REINVENT4 e DrugEx (Zinc + Dopamine, folds 1–5). Depois compõe tabelas A/B/C.
"""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
PY = ROOT / "venv" / "bin" / "python"
if not PY.exists():
    PY = Path(sys.executable)

ZINC_TRN = ROOT / "datasets/zinc_small/Zinc_Small_TRN_fold{fold}.csv"
DOP_TRN = ROOT / "datasets/dopamine/Dopamine_TRN_fold{fold}.csv"


def export_reinvent(fold_dir: Path) -> Path:
    """Converte generated_raw.csv → generated_candidates.csv (contrato shared metrics)."""
    raw = fold_dir / "generated_raw.csv"
    out = fold_dir / "generated_candidates.csv"
    if not raw.exists():
        raise FileNotFoundError(raw)
    df = pd.read_csv(raw)
    # REINVENT sampling output
    if {"Input_SMILES", "SMILES"}.issubset(df.columns):
        export = pd.DataFrame(
            {
                "seed_smiles": df["Input_SMILES"].astype(str),
                "final_smiles": df["SMILES"].astype(str),
            }
        )
    elif {"seed_smiles", "final_smiles"}.issubset(df.columns):
        export = df[["seed_smiles", "final_smiles"]].copy()
    else:
        raise ValueError(f"Colunas inesperadas em {raw}: {list(df.columns)}")
    # drop empty SMILES
    export = export[export["final_smiles"].str.len() > 0]
    export.to_csv(out, index=False)
    return out


def run_metrics(candidates: Path, train: Path, out_dir: Path, prefix: str) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    cmd = [
        str(PY),
        str(ROOT / "Evaluation" / "scripts" / "shared_generation_metrics.py"),
        "--candidates_csv",
        str(candidates),
        "--train_csv",
        str(train),
        "--output_dir",
        str(out_dir),
        "--output_prefix",
        prefix,
    ]
    print(f"[RUN ] {' '.join(cmd)}")
    subprocess.run(cmd, cwd=str(ROOT), check=True)


def main() -> None:
    jobs = []

    # REINVENT4
    for ds, trn_tpl in [("zinc", ZINC_TRN), ("dopamine", DOP_TRN)]:
        for fold in range(1, 6):
            fold_dir = ROOT / "Reinvent4" / "results" / f"{ds}_fold{fold}"
            cand = export_reinvent(fold_dir)
            out = fold_dir  # metrics next to results
            jobs.append(
                (
                    cand,
                    Path(str(trn_tpl).format(fold=fold)),
                    out,
                    "metrics_N32",
                    f"REINVENT4 {ds} fold{fold}",
                )
            )

    # DrugEx (já tem generated_candidates.csv)
    for ds, trn_tpl in [("zinc", ZINC_TRN), ("dopamine", DOP_TRN)]:
        for fold in range(1, 6):
            fold_dir = ROOT / "DrugEx" / "results" / f"{ds}_fold{fold}_graph_rl_fragcond_murcko"
            cand = fold_dir / "generated_candidates.csv"
            if not cand.exists():
                raise FileNotFoundError(cand)
            jobs.append(
                (
                    cand,
                    Path(str(trn_tpl).format(fold=fold)),
                    fold_dir,
                    "metrics_N32",
                    f"DrugEx {ds} fold{fold}",
                )
            )

    for cand, train, out_dir, prefix, label in jobs:
        print(f"\n======== {label} ========")
        run_metrics(cand, train, out_dir, prefix)

    print("\n[RUN ] compose tables A/B/C (all methods)")
    subprocess.run(
        [str(PY), str(ROOT / "Evaluation/compose_paper_tables_ABC.py")],
        cwd=str(ROOT),
        check=True,
    )


if __name__ == "__main__":
    main()
