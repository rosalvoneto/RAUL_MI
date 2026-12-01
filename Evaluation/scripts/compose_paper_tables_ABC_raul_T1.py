#!/usr/bin/env python3
"""Compose paper tables A/B/C for RAUL T=1 from metrics_T1_N32_summary.json folds."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "Evaluation" / "tables"
TEMP = 1.0
N_CAND = 32


def mean_std(vals: list[float]) -> tuple[float, float]:
    a = np.asarray(vals, dtype=float)
    if len(a) == 0:
        return float("nan"), float("nan")
    if len(a) == 1:
        return float(a[0]), 0.0
    return float(np.mean(a)), float(np.std(a, ddof=1))


def load_summary(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def get_mean(d: dict, key: str) -> float:
    v = d[key]
    if isinstance(v, dict) and "mean" in v:
        return float(v["mean"])
    return float(v)


def collect(dataset: str) -> list[dict]:
    rows = []
    if dataset == "Zinc":
        prefix = "zinc_small"
        n_analogs_default = 38
    else:
        prefix = "dopamine"
        n_analogs_default = 40

    for fold in range(1, 6):
        d = ROOT / "RAUL" / "results" / f"{prefix}_fold{fold}_temperature_last"
        p = d / "metrics_T1_N32_summary.json"
        if not p.exists():
            raise FileNotFoundError(p)
        s = load_summary(p)
        n_analogs = int(s.get("n_analogs", n_analogs_default))
        total = int(s.get("total_candidates", n_analogs * N_CAND))
        aws = int(s["analogs_with_success"])
        aws_nt = int(s.get("analogs_with_success_no_tan", 0))
        abs_ = int(s.get("analogs_best_success", 0))
        abs_nt = int(s.get("analogs_best_success_no_tan", 0))
        rows.append(
            {
                "dataset": dataset,
                "fold": fold,
                "method": "RAUL",
                "n_analogs": n_analogs,
                "n_candidates_per_lead": N_CAND,
                "total_candidates": total,
                "temperature": TEMP,
                "pooled_success_rate": float(s["pooled_success_rate"]),
                "pooled_success_no_tan_rate": float(s["pooled_success_no_tan_rate"]),
                "pooled_logp_ok_rate": float(s["pooled_logp_ok_rate"]),
                "pooled_qed_ok_rate": float(s["pooled_qed_ok_rate"]),
                "pooled_tanimoto_ok_rate": float(s["pooled_tanimoto_ok_rate"]),
                "pooled_sa_ok_rate": float(s["pooled_sa_ok_rate"]),
                "validity_mean": get_mean(s, "validity"),
                "uniqueness_mean": get_mean(s, "uniqueness"),
                "novelty_mean": get_mean(s, "novelty"),
                "internal_diversity_mean": get_mean(s, "internal_diversity"),
                "analogs_with_success": aws,
                "analogs_with_success_no_tan": aws_nt,
                "analogs_with_success_fmt": f"{aws}/{n_analogs}",
                "analogs_best_success": abs_,
                "analogs_best_success_no_tan": abs_nt,
                "analogs_best_success_fmt": f"{abs_}/{n_analogs}",
                "analogs_best_success_frac": abs_ / n_analogs if n_analogs else float("nan"),
                "analogs_best_success_no_tan_frac": abs_nt / n_analogs if n_analogs else float("nan"),
                "source_summary_path": str(p.relative_to(ROOT)),
                "notes": "RAUL T=1 N=32; shared_generation_metrics",
            }
        )
    return rows


def aggregate_A(per_fold: list[dict]) -> dict:
    r0 = per_fold[0]
    def agg(key):
        m, s = mean_std([r[key] for r in per_fold])
        return m, s

    out = {
        "dataset": r0["dataset"],
        "method": "RAUL",
        "n_folds": len(per_fold),
        "n_analogs_per_fold": r0["n_analogs"],
        "n_candidates_per_lead": N_CAND,
        "temperature": TEMP,
        "value_kind": "pooled_over_folds",
    }
    for col, src in [
        ("pooled_success_rate", "pooled_success_rate"),
        ("pooled_success_no_tan_rate", "pooled_success_no_tan_rate"),
        ("validity", "validity_mean"),
        ("uniqueness", "uniqueness_mean"),
        ("novelty", "novelty_mean"),
        ("internal_diversity", "internal_diversity_mean"),
        ("analogs_with_success", "analogs_with_success"),
    ]:
        m, s = agg(src)
        out[f"{col}_mean"] = m
        out[f"{col}_std"] = s
    aws_m, aws_s = agg("analogs_with_success")
    n = r0["n_analogs"]
    out["analogs_with_success_fmt_mean"] = f"{aws_m:.1f}/{n}"
    out["source_summary_glob"] = (
        f"RAUL/results/{'zinc_small' if r0['dataset']=='Zinc' else 'dopamine'}"
        f"_fold{{1-5}}_temperature_last/metrics_T1_N32_summary.json"
    )
    out["notes"] = "mean±std over 5 folds; pooled_* from each fold summary"
    return out


def aggregate_B(per_fold: list[dict]) -> dict:
    r0 = per_fold[0]
    out = {
        "dataset": r0["dataset"],
        "method": "RAUL",
        "n_folds": len(per_fold),
        "n_analogs_per_fold": r0["n_analogs"],
        "n_candidates_per_lead": N_CAND,
        "temperature": TEMP,
        "value_kind": "pooled_over_folds",
    }
    for col in [
        "pooled_logp_ok_rate",
        "pooled_qed_ok_rate",
        "pooled_tanimoto_ok_rate",
        "pooled_sa_ok_rate",
        "pooled_success_no_tan_rate",
        "pooled_success_rate",
        "analogs_best_success_frac",
        "analogs_best_success_no_tan_frac",
    ]:
        m, s = mean_std([r[col] for r in per_fold])
        out[f"{col}_mean"] = m
        out[f"{col}_std"] = s
    out["source_summary_glob"] = (
        f"RAUL/results/{'zinc_small' if r0['dataset']=='Zinc' else 'dopamine'}"
        f"_fold{{1-5}}_temperature_last/metrics_T1_N32_summary.json"
    )
    out["notes"] = "Modo A pooled rates; Modo B best_* frac = analogs_best_*/n_analogs"
    return out


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    zinc = collect("Zinc")
    dop = collect("Dopamine")
    per_fold = zinc + dop

    df_c = pd.DataFrame(per_fold)
    # column order matching skeleton (RAUL rows only for filled file)
    c_cols = [
        "dataset", "fold", "method", "n_analogs", "n_candidates_per_lead",
        "total_candidates", "temperature",
        "pooled_success_rate", "pooled_success_no_tan_rate",
        "pooled_logp_ok_rate", "pooled_qed_ok_rate", "pooled_tanimoto_ok_rate",
        "pooled_sa_ok_rate", "validity_mean", "uniqueness_mean", "novelty_mean",
        "internal_diversity_mean", "analogs_with_success",
        "analogs_with_success_no_tan", "analogs_with_success_fmt",
        "analogs_best_success", "analogs_best_success_no_tan",
        "analogs_best_success_fmt", "source_summary_path", "notes",
    ]
    path_c = OUT / "table_C_per_fold_RAUL_T1.csv"
    df_c[c_cols].to_csv(path_c, index=False)

    df_a = pd.DataFrame([aggregate_A(zinc), aggregate_A(dop)])
    path_a = OUT / "table_A_main_comparison_RAUL_T1.csv"
    df_a.to_csv(path_a, index=False)

    df_b = pd.DataFrame([aggregate_B(zinc), aggregate_B(dop)])
    path_b = OUT / "table_B_property_ok_RAUL_T1.csv"
    df_b.to_csv(path_b, index=False)

    print(f"Wrote {path_a}")
    print(f"Wrote {path_b}")
    print(f"Wrote {path_c}")
    print("--- Table A preview ---")
    print(df_a.to_string(index=False))
    print("--- Table B preview ---")
    print(df_b.to_string(index=False))
    print("--- Table C (RAUL) preview ---")
    print(df_c[["dataset", "fold", "pooled_success_rate", "analogs_with_success_fmt",
                "uniqueness_mean", "internal_diversity_mean"]].to_string(index=False))


if __name__ == "__main__":
    main()
