#!/usr/bin/env python3
"""Compose paper tables A/B/C for RAUL / REINVENT4 / DrugEx from metrics summaries."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "Evaluation" / "tables"
N_CAND = 32

# (method, dataset_label, fold) → summary path + temperature (None = N/A)
METHOD_SPECS = {
    "RAUL": {
        "Zinc": {
            "summary": ROOT
            / "RAUL/results/zinc_small_fold{fold}_temperature_last/metrics_T1_N32_summary.json",
            "temperature": 1.0,
            "n_analogs_default": 38,
        },
        "Dopamine": {
            "summary": ROOT
            / "RAUL/results/dopamine_fold{fold}_temperature_last/metrics_T1_N32_summary.json",
            "temperature": 1.0,
            "n_analogs_default": 40,
        },
    },
    "REINVENT4": {
        "Zinc": {
            "summary": ROOT / "Reinvent4/results/zinc_fold{fold}/metrics_N32_summary.json",
            "temperature": None,
            "n_analogs_default": 38,
        },
        "Dopamine": {
            "summary": ROOT / "Reinvent4/results/dopamine_fold{fold}/metrics_N32_summary.json",
            "temperature": None,
            "n_analogs_default": 40,
        },
    },
    "DrugEx": {
        "Zinc": {
            "summary": ROOT
            / "DrugEx/results/zinc_fold{fold}_graph_rl_fragcond_murcko/metrics_N32_summary.json",
            "temperature": None,
            "n_analogs_default": 38,
        },
        "Dopamine": {
            "summary": ROOT
            / "DrugEx/results/dopamine_fold{fold}_graph_rl_fragcond_murcko/metrics_N32_summary.json",
            "temperature": None,
            "n_analogs_default": 40,
        },
    },
}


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


def collect(method: str, dataset: str) -> list[dict]:
    spec = METHOD_SPECS[method][dataset]
    rows = []
    for fold in range(1, 6):
        p = Path(str(spec["summary"]).format(fold=fold))
        if not p.exists():
            raise FileNotFoundError(p)
        s = load_summary(p)
        n_default = int(spec["n_analogs_default"])
        n_analogs = int(s.get("n_analogs", n_default))
        total = int(s.get("total_candidates", n_analogs * N_CAND))
        aws = int(s["analogs_with_success"])
        aws_nt = int(s.get("analogs_with_success_no_tan", 0))
        abs_ = int(s.get("analogs_best_success", 0))
        abs_nt = int(s.get("analogs_best_success_no_tan", 0))
        temp = spec["temperature"]
        rows.append(
            {
                "dataset": dataset,
                "fold": fold,
                "method": method,
                "n_analogs": n_analogs,
                "n_analogs_protocol": n_default,
                "n_candidates_per_lead": N_CAND,
                "total_candidates": total,
                "temperature": temp if temp is not None else "",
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
                "analogs_best_success_no_tan_frac": (
                    abs_nt / n_analogs if n_analogs else float("nan")
                ),
                "source_summary_path": str(p.relative_to(ROOT)),
                "notes": (
                    f"{method} N≈32; shared_generation_metrics; "
                    f"n_analogs={n_analogs}/{n_default} leads com candidatos"
                ),
            }
        )
    return rows


def aggregate_A(per_fold: list[dict]) -> dict:
    r0 = per_fold[0]
    out = {
        "dataset": r0["dataset"],
        "method": r0["method"],
        "n_folds": len(per_fold),
        "n_analogs_per_fold_mean": mean_std([r["n_analogs"] for r in per_fold])[0],
        "n_analogs_protocol": r0["n_analogs_protocol"],
        "n_candidates_per_lead": N_CAND,
        "temperature": r0["temperature"],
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
        m, s = mean_std([r[src] for r in per_fold])
        out[f"{col}_mean"] = m
        out[f"{col}_std"] = s
    aws_m, _ = mean_std([r["analogs_with_success"] for r in per_fold])
    out["analogs_with_success_fmt_mean"] = f"{aws_m:.1f}/{r0['n_analogs_protocol']}"
    out["source_summary_glob"] = str(
        METHOD_SPECS[r0["method"]][r0["dataset"]]["summary"]
    ).replace(str(ROOT) + "/", "").replace("{fold}", "{1-5}")
    out["notes"] = (
        "mean±std over 5 folds; pooled_* from each fold; "
        "n_analogs may be < protocol if some leads failed generation"
    )
    return out


def aggregate_B(per_fold: list[dict]) -> dict:
    r0 = per_fold[0]
    out = {
        "dataset": r0["dataset"],
        "method": r0["method"],
        "n_folds": len(per_fold),
        "n_analogs_per_fold_mean": mean_std([r["n_analogs"] for r in per_fold])[0],
        "n_analogs_protocol": r0["n_analogs_protocol"],
        "n_candidates_per_lead": N_CAND,
        "temperature": r0["temperature"],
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
    out["source_summary_glob"] = str(
        METHOD_SPECS[r0["method"]][r0["dataset"]]["summary"]
    ).replace(str(ROOT) + "/", "").replace("{fold}", "{1-5}")
    out["notes"] = "Modo A pooled rates; Modo B best_* frac = analogs_best_*/n_analogs"
    return out


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    per_fold: list[dict] = []
    for method in ("RAUL", "REINVENT4", "DrugEx"):
        for dataset in ("Zinc", "Dopamine"):
            per_fold.extend(collect(method, dataset))

    # order like skeleton: dataset, fold, method
    method_order = {"RAUL": 0, "REINVENT4": 1, "DrugEx": 2}
    df_c = pd.DataFrame(per_fold)
    df_c["_m"] = df_c["method"].map(method_order)
    df_c["_d"] = df_c["dataset"].map({"Zinc": 0, "Dopamine": 1})
    df_c = df_c.sort_values(["_d", "fold", "_m"]).drop(columns=["_m", "_d"])

    c_cols = [
        "dataset",
        "fold",
        "method",
        "n_analogs",
        "n_analogs_protocol",
        "n_candidates_per_lead",
        "total_candidates",
        "temperature",
        "pooled_success_rate",
        "pooled_success_no_tan_rate",
        "pooled_logp_ok_rate",
        "pooled_qed_ok_rate",
        "pooled_tanimoto_ok_rate",
        "pooled_sa_ok_rate",
        "validity_mean",
        "uniqueness_mean",
        "novelty_mean",
        "internal_diversity_mean",
        "analogs_with_success",
        "analogs_with_success_no_tan",
        "analogs_with_success_fmt",
        "analogs_best_success",
        "analogs_best_success_no_tan",
        "analogs_best_success_fmt",
        "source_summary_path",
        "notes",
    ]
    path_c = OUT / "table_C_per_fold_all_methods.csv"
    df_c[c_cols].to_csv(path_c, index=False)

    a_rows = []
    b_rows = []
    for dataset in ("Zinc", "Dopamine"):
        for method in ("RAUL", "REINVENT4", "DrugEx"):
            rows = [r for r in per_fold if r["dataset"] == dataset and r["method"] == method]
            a_rows.append(aggregate_A(rows))
            b_rows.append(aggregate_B(rows))

    path_a = OUT / "table_A_main_comparison_all_methods.csv"
    path_b = OUT / "table_B_property_ok_all_methods.csv"
    pd.DataFrame(a_rows).to_csv(path_a, index=False)
    pd.DataFrame(b_rows).to_csv(path_b, index=False)

    # also method-specific convenience copies
    for method, tag in [("REINVENT4", "REINVENT4"), ("DrugEx", "DrugEx")]:
        m_rows = [r for r in per_fold if r["method"] == method]
        pd.DataFrame(m_rows)[c_cols].to_csv(
            OUT / f"table_C_per_fold_{tag}_N32.csv", index=False
        )
        pd.DataFrame(
            [aggregate_A([r for r in m_rows if r["dataset"] == ds]) for ds in ("Zinc", "Dopamine")]
        ).to_csv(OUT / f"table_A_main_comparison_{tag}_N32.csv", index=False)
        pd.DataFrame(
            [aggregate_B([r for r in m_rows if r["dataset"] == ds]) for ds in ("Zinc", "Dopamine")]
        ).to_csv(OUT / f"table_B_property_ok_{tag}_N32.csv", index=False)

    print(f"Wrote {path_a}")
    print(f"Wrote {path_b}")
    print(f"Wrote {path_c}")
    print("--- Table A ---")
    print(
        pd.DataFrame(a_rows)[
            [
                "dataset",
                "method",
                "pooled_success_rate_mean",
                "pooled_success_rate_std",
                "uniqueness_mean",
                "analogs_with_success_fmt_mean",
            ]
        ].to_string(index=False)
    )


if __name__ == "__main__":
    main()
