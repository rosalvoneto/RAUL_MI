"""
shared_generation_metrics.py — Métricas de avaliação de geração molecular
(method-agnostic): reutilizável por RAUL, REINVENT4 e DrugEx.

Vive no nível do projeto de pesquisa (Evaluation/), FORA do pacote RAUL/,
porque também será usado para avaliar as saídas do REINVENT4 e do DrugEx,
que não fazem parte do pacote RAUL/.

O critério de sucesso (utilidade conjunta + limiar binário C1+SA) é o mesmo
compartilhado entre os três métodos e é importado de forma explícita e
documentada de Evaluation/poc4_reachability_c1_sa_lameijer9 (fonte única do
critério já validado). Os helpers de propriedades/fingerprint também são
reaproveitados dos módulos já padronizados no projeto.

Este módulo NÃO importa nada de dentro de RAUL/.

Contrato de entrada (IDÊNTICO para os três métodos):
    generated: dict[str, list[str]]
        chave  = SMILES-semente (análogo lead do TST)
        valor  = lista de N SMILES candidatos gerados por aquele método

    train_canonical: set[str]
        SMILES canônicos do conjunto de TREINO (para checagem de novidade)

O módulo NÃO contém nenhuma lógica específica de RAUL/REINVENT4/DrugEx:
apenas processa as listas de SMILES recebidas.

Métricas (por análogo E agregadas sobre todo o TST):
    1. success_rate  — fração dos N candidatos que satisfazem C1+SA completo
                       (LogP∈[2,3] ∧ QED≥thr ∧ Tan(lead)≥thr ∧ SA≤sa_max),
                       via binary_success_c1_sa importado (limiares brutos).
    2. validity      — fração dos N que sanitizam sem erro no RDKit.
    3. uniqueness    — fração de SMILES canônicos ÚNICOS entre os candidatos
                       VÁLIDOS (inválidos não entram no denominador).
    4. novelty       — fração dos únicos-e-válidos cujo canônico NÃO está no treino.
    5. internal_diversity — distância média de Tanimoto par-a-par (1 - sim)
                       entre candidatos válidos e únicos, Morgan (r=2, 2048 bits).

Indicadores adicionais (mesmos limiares brutos C1+SA):
    Modo A — sobre todos os N candidatos por análogo (inválidos = falha no numerador;
              denominador = N, como em success_rate):
        - taxas por propriedade: logp_ok_rate, qed_ok_rate, tanimoto_ok_rate, sa_ok_rate
        - success_no_tan_rate: LogP ∧ QED ∧ SA (sem Tan≥thr)
    Modo B — um candidato “best” por análogo = máx. poc4_joint_utility
              (utility_form="product", m_logp/m_sa default) entre válidos apenas;
              se nenhum válido → campos best_* = NaN:
        - best_smiles, best_utility
        - best_{logp,qed,tanimoto,sa}_ok, best_success, best_success_no_tan
"""

from __future__ import annotations

import os

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))
_SCRIPTS = Path(__file__).resolve().parent
if str(_SCRIPTS) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS))

# --- Critério e limiares C1+SA já validados (NÃO reimplementar) ---
from poc4_reachability_c1_sa_lameijer9 import (
    DEFAULT_M_LOGP,
    DEFAULT_M_SA,
    DEFAULT_QED_THRESHOLD,
    DEFAULT_SA_MAX,
    DEFAULT_TANIMOTO_THRESHOLD,
    binary_success_c1_sa,
    poc4_joint_utility,
)

# --- Propriedades / SA / Tanimoto / fingerprint já padronizados no projeto ---
from poc4_sa_score import calculate_sa
from Evaluation.poc_reachability_test_qed_logp import mol_logp_qed
from Evaluation.poc_reachability_test_qed_logp_tanimoto import tanimoto_to_lead
from Evaluation.greedy_baseline import canonical_smiles
from Services.load_files_smiles import (
    calculate_tanimoto_similarity,
    get_morgan_fingerprint,
)

# Banda de LogP do C1 endurecido (os defaults do poc4 são 1.0/1.0; a banda
# [2,3] é fixada aqui a partir do objetivo C1+SA já documentado no projeto).
DEFAULT_LOGP_MIN = 2.0
DEFAULT_LOGP_MAX = 3.0

PER_ANALOG_COLUMNS = [
    "seed_smiles",
    "n_candidates",
    "n_valid",
    "n_unique_valid",
    "n_novel",
    "n_success",
    "success_rate",
    "validity",
    "uniqueness",
    "novelty",
    "internal_diversity",
    # Modo A — contagens / taxas sobre N candidatos
    "n_logp_ok",
    "n_qed_ok",
    "n_tanimoto_ok",
    "n_sa_ok",
    "n_success_no_tan",
    "logp_ok_rate",
    "qed_ok_rate",
    "tanimoto_ok_rate",
    "sa_ok_rate",
    "success_no_tan_rate",
    # Modo B — melhor candidato por utilidade conjunta (produto)
    "best_smiles",
    "best_utility",
    "best_logp_ok",
    "best_qed_ok",
    "best_tanimoto_ok",
    "best_sa_ok",
    "best_success",
    "best_success_no_tan",
]

_MODE_A_RATE_COLS = [
    "logp_ok_rate",
    "qed_ok_rate",
    "tanimoto_ok_rate",
    "sa_ok_rate",
    "success_no_tan_rate",
]

_MODE_B_FLAG_COLS = [
    "best_logp_ok",
    "best_qed_ok",
    "best_tanimoto_ok",
    "best_sa_ok",
    "best_success",
    "best_success_no_tan",
]


def _binary_success_no_tan(
    logp, qed, sa, *,
    logp_min: float, logp_max: float, qed_threshold: float, sa_max: float,
) -> bool:
    """Sucesso secundário: LogP ∧ QED ∧ SA (mesmos limiares C1+SA, sem Tan)."""
    if logp is None or qed is None or sa is None:
        return False
    return (
        (logp_min <= logp <= logp_max)
        and (qed >= qed_threshold)
        and (sa <= sa_max)
    )


def _prop_ok_flags(
    logp, qed, tan, sa, *,
    logp_min: float, logp_max: float,
    qed_threshold: float, tanimoto_threshold: float, sa_max: float,
) -> tuple[bool, bool, bool, bool]:
    return (
        logp is not None and logp_min <= logp <= logp_max,
        qed is not None and qed >= qed_threshold,
        tan is not None and tan >= tanimoto_threshold,
        sa is not None and sa <= sa_max,
    )


def _sanitizable(smiles: str) -> Chem.Mol | None:
    """Retorna Mol se MolFromSmiles != None e SanitizeMol não lança; senão None."""
    if smiles is None:
        return None
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    try:
        Chem.SanitizeMol(mol)
    except Exception:
        return None
    return mol


def _internal_diversity(canonical_valid_unique: list[str]) -> float:
    """Distância média de Tanimoto par-a-par (1 - sim) sobre Morgan r=2/2048.

    NaN se houver menos de 2 candidatos (par-a-par indefinido).
    """
    fps = []
    for smi in canonical_valid_unique:
        fp = get_morgan_fingerprint(smi, radius=2, n_bits=2048)
        if fp is not None:
            fps.append(fp)
    if len(fps) < 2:
        return float("nan")
    dists = []
    for i in range(len(fps)):
        for j in range(i + 1, len(fps)):
            sim = calculate_tanimoto_similarity(fps[i], fps[j])
            dists.append(1.0 - sim)
    return float(np.mean(dists)) if dists else float("nan")


def compute_analog_metrics(
    seed_smiles: str,
    candidates: list[str],
    train_canonical: set[str],
    *,
    logp_min: float = DEFAULT_LOGP_MIN,
    logp_max: float = DEFAULT_LOGP_MAX,
    qed_threshold: float = DEFAULT_QED_THRESHOLD,
    tanimoto_threshold: float = DEFAULT_TANIMOTO_THRESHOLD,
    sa_max: float = DEFAULT_SA_MAX,
    m_logp: float = DEFAULT_M_LOGP,
    m_sa: float = DEFAULT_M_SA,
) -> dict:
    """Calcula as 5 métricas (+ indicadores A/B) para UM análogo."""
    n = len(candidates)
    lead_fp = get_morgan_fingerprint(seed_smiles, radius=2, n_bits=2048)

    n_success = 0
    n_logp_ok = 0
    n_qed_ok = 0
    n_tanimoto_ok = 0
    n_sa_ok = 0
    n_success_no_tan = 0
    valid_canonicals: list[str] = []

    best_smiles = None
    best_utility = float("-inf")
    best_flags = None  # (logp_ok, qed_ok, tan_ok, sa_ok, success, success_no_tan)

    for cand in candidates:
        mol = _sanitizable(cand)
        if mol is None:
            continue  # inválido: falha no numerador; permanece no denominador N
        canon = canonical_smiles(cand)
        if canon is None:
            continue
        valid_canonicals.append(canon)

        logp, qed = mol_logp_qed(cand)
        tan = tanimoto_to_lead(cand, lead_fp)
        sa = calculate_sa(cand)

        logp_ok, qed_ok, tan_ok, sa_ok = _prop_ok_flags(
            logp, qed, tan, sa,
            logp_min=logp_min, logp_max=logp_max,
            qed_threshold=qed_threshold, tanimoto_threshold=tanimoto_threshold,
            sa_max=sa_max,
        )
        if logp_ok:
            n_logp_ok += 1
        if qed_ok:
            n_qed_ok += 1
        if tan_ok:
            n_tanimoto_ok += 1
        if sa_ok:
            n_sa_ok += 1

        success = binary_success_c1_sa(
            logp, qed, tan, sa,
            logp_min=logp_min, logp_max=logp_max,
            qed_threshold=qed_threshold, tanimoto_threshold=tanimoto_threshold,
            sa_max=sa_max,
        )
        if success:
            n_success += 1

        success_no_tan = _binary_success_no_tan(
            logp, qed, sa,
            logp_min=logp_min, logp_max=logp_max,
            qed_threshold=qed_threshold, sa_max=sa_max,
        )
        if success_no_tan:
            n_success_no_tan += 1

        util = poc4_joint_utility(
            logp, qed, tan, sa,
            logp_min=logp_min, logp_max=logp_max, m_logp=m_logp,
            qed_threshold=qed_threshold, tanimoto_threshold=tanimoto_threshold,
            sa_max=sa_max, m_sa=m_sa, utility_form="product",
        )
        if util > best_utility:
            best_utility = util
            best_smiles = cand
            best_flags = (
                float(logp_ok), float(qed_ok), float(tan_ok), float(sa_ok),
                float(success), float(success_no_tan),
            )

    n_valid = len(valid_canonicals)
    unique_valid = sorted(set(valid_canonicals))
    n_unique_valid = len(unique_valid)
    n_novel = sum(1 for c in unique_valid if c not in train_canonical)

    success_rate = n_success / n if n else float("nan")
    validity = n_valid / n if n else float("nan")
    uniqueness = n_unique_valid / n_valid if n_valid else float("nan")
    novelty = n_novel / n_unique_valid if n_unique_valid else float("nan")
    internal_diversity = _internal_diversity(unique_valid)

    def _rate(count: int) -> float:
        return count / n if n else float("nan")

    if best_flags is None:
        best_smiles_out = ""
        best_utility_out = float("nan")
        best_logp_ok = best_qed_ok = best_tanimoto_ok = best_sa_ok = float("nan")
        best_success = best_success_no_tan = float("nan")
    else:
        best_smiles_out = best_smiles
        best_utility_out = float(best_utility)
        (
            best_logp_ok, best_qed_ok, best_tanimoto_ok, best_sa_ok,
            best_success, best_success_no_tan,
        ) = best_flags

    return {
        "seed_smiles": seed_smiles,
        "n_candidates": n,
        "n_valid": n_valid,
        "n_unique_valid": n_unique_valid,
        "n_novel": n_novel,
        "n_success": n_success,
        "success_rate": success_rate,
        "validity": validity,
        "uniqueness": uniqueness,
        "novelty": novelty,
        "internal_diversity": internal_diversity,
        "n_logp_ok": n_logp_ok,
        "n_qed_ok": n_qed_ok,
        "n_tanimoto_ok": n_tanimoto_ok,
        "n_sa_ok": n_sa_ok,
        "n_success_no_tan": n_success_no_tan,
        "logp_ok_rate": _rate(n_logp_ok),
        "qed_ok_rate": _rate(n_qed_ok),
        "tanimoto_ok_rate": _rate(n_tanimoto_ok),
        "sa_ok_rate": _rate(n_sa_ok),
        "success_no_tan_rate": _rate(n_success_no_tan),
        "best_smiles": best_smiles_out,
        "best_utility": best_utility_out,
        "best_logp_ok": best_logp_ok,
        "best_qed_ok": best_qed_ok,
        "best_tanimoto_ok": best_tanimoto_ok,
        "best_sa_ok": best_sa_ok,
        "best_success": best_success,
        "best_success_no_tan": best_success_no_tan,
    }


def compute_generation_metrics(
    generated: dict[str, list[str]],
    train_canonical: set[str],
    *,
    logp_min: float = DEFAULT_LOGP_MIN,
    logp_max: float = DEFAULT_LOGP_MAX,
    qed_threshold: float = DEFAULT_QED_THRESHOLD,
    tanimoto_threshold: float = DEFAULT_TANIMOTO_THRESHOLD,
    sa_max: float = DEFAULT_SA_MAX,
    m_logp: float = DEFAULT_M_LOGP,
    m_sa: float = DEFAULT_M_SA,
) -> tuple[pd.DataFrame, dict]:
    """Processa o dicionário {semente: [candidatos]} e devolve (per_analog_df, summary).

    per_analog_df: uma linha por análogo, com as 5 métricas (+ contagens + A/B).
    summary: agregados média ± desvio sobre os análogos do TST.

    Totalmente agnóstico de COMO os candidatos foram gerados.
    """
    rows = []
    for seed, candidates in generated.items():
        rows.append(
            compute_analog_metrics(
                seed, list(candidates), train_canonical,
                logp_min=logp_min, logp_max=logp_max,
                qed_threshold=qed_threshold, tanimoto_threshold=tanimoto_threshold,
                sa_max=sa_max, m_logp=m_logp, m_sa=m_sa,
            )
        )

    per_analog = pd.DataFrame(rows, columns=PER_ANALOG_COLUMNS)

    metric_cols = [
        "success_rate", "validity", "uniqueness", "novelty", "internal_diversity",
        *_MODE_A_RATE_COLS,
    ]
    summary: dict = {
        "n_analogs": int(len(per_analog)),
        "criterion": {
            "logp_min": logp_min, "logp_max": logp_max,
            "qed_threshold": qed_threshold,
            "tanimoto_threshold": tanimoto_threshold,
            "sa_max": sa_max,
            "m_logp": m_logp,
            "m_sa": m_sa,
            "utility_form": "product",
        },
    }
    for col in metric_cols:
        vals = per_analog[col].to_numpy(dtype=float)
        finite = vals[np.isfinite(vals)]
        summary[col] = {
            "mean": float(np.mean(finite)) if finite.size else float("nan"),
            "std": float(np.std(finite, ddof=0)) if finite.size else float("nan"),
            "n_defined": int(finite.size),
        }

    # Sucesso / OK "pooled" sobre todos os candidatos (soma de acertos / soma de N)
    total_candidates = int(per_analog["n_candidates"].sum())
    total_success = int(per_analog["n_success"].sum())
    summary["pooled_success_rate"] = (
        total_success / total_candidates if total_candidates else float("nan")
    )
    summary["total_candidates"] = total_candidates
    summary["total_success"] = total_success
    summary["analogs_with_success"] = int((per_analog["n_success"] > 0).sum())

    pooled_count_map = {
        "pooled_logp_ok_rate": "n_logp_ok",
        "pooled_qed_ok_rate": "n_qed_ok",
        "pooled_tanimoto_ok_rate": "n_tanimoto_ok",
        "pooled_sa_ok_rate": "n_sa_ok",
        "pooled_success_no_tan_rate": "n_success_no_tan",
    }
    for pooled_key, count_col in pooled_count_map.items():
        total_ok = int(per_analog[count_col].sum())
        summary[pooled_key] = (
            total_ok / total_candidates if total_candidates else float("nan")
        )
        summary[f"total_{count_col[2:]}"] = total_ok  # total_logp_ok, etc.

    summary["analogs_with_success_no_tan"] = int(
        (per_analog["n_success_no_tan"] > 0).sum()
    )

    # Modo B: média dos flags do best (= fração de análogos cujo best satisfaz…)
    for col in _MODE_B_FLAG_COLS:
        vals = per_analog[col].to_numpy(dtype=float)
        finite = vals[np.isfinite(vals)]
        summary[col] = {
            "mean": float(np.mean(finite)) if finite.size else float("nan"),
            "n_defined": int(finite.size),
        }
    util_vals = per_analog["best_utility"].to_numpy(dtype=float)
    util_finite = util_vals[np.isfinite(util_vals)]
    summary["best_utility"] = {
        "mean": float(np.mean(util_finite)) if util_finite.size else float("nan"),
        "std": float(np.std(util_finite, ddof=0)) if util_finite.size else float("nan"),
        "n_defined": int(util_finite.size),
    }

    best_succ = per_analog["best_success"].to_numpy(dtype=float)
    best_succ_nt = per_analog["best_success_no_tan"].to_numpy(dtype=float)
    summary["analogs_best_success"] = int(np.nansum(best_succ))
    summary["analogs_best_success_no_tan"] = int(np.nansum(best_succ_nt))

    return per_analog, summary


def summary_to_text(summary: dict) -> str:
    """Formata o resumo agregado como texto legível."""
    c = summary["criterion"]
    lines = [
        "Métricas agregadas (média ± desvio sobre os análogos do TST)",
        "-" * 60,
        f"n_analogs                 = {summary['n_analogs']}",
        (
            "critério C1+SA            = "
            f"LogP∈[{c['logp_min']},{c['logp_max']}] ∧ QED≥{c['qed_threshold']} "
            f"∧ Tan≥{c['tanimoto_threshold']} ∧ SA≤{c['sa_max']}"
        ),
        (
            "sucesso sem Tan           = "
            f"LogP∈[{c['logp_min']},{c['logp_max']}] ∧ QED≥{c['qed_threshold']} "
            f"∧ SA≤{c['sa_max']}"
        ),
        (
            "best utility (produto)    = "
            f"m_logp={c.get('m_logp', DEFAULT_M_LOGP)} "
            f"m_sa={c.get('m_sa', DEFAULT_M_SA)}"
        ),
        "",
        "--- 5 métricas originais ---",
    ]
    for col in ["success_rate", "validity", "uniqueness", "novelty", "internal_diversity"]:
        s = summary[col]
        lines.append(
            f"{col:20s} = {s['mean']:.4f} ± {s['std']:.4f}  (n_def={s['n_defined']})"
        )
    lines += [
        "",
        f"pooled_success_rate  = {summary['pooled_success_rate']:.4f} "
        f"({summary['total_success']}/{summary['total_candidates']} candidatos)",
        f"analogs_with_success = {summary['analogs_with_success']}/{summary['n_analogs']}",
        "",
        "--- Modo A: OK por propriedade / sucesso sem Tan (sobre N) ---",
    ]
    for col in _MODE_A_RATE_COLS:
        s = summary[col]
        lines.append(
            f"{col:20s} = {s['mean']:.4f} ± {s['std']:.4f}  (n_def={s['n_defined']})"
        )
    lines += [
        "",
        f"pooled_logp_ok_rate         = {summary['pooled_logp_ok_rate']:.4f} "
        f"({summary['total_logp_ok']}/{summary['total_candidates']})",
        f"pooled_qed_ok_rate          = {summary['pooled_qed_ok_rate']:.4f} "
        f"({summary['total_qed_ok']}/{summary['total_candidates']})",
        f"pooled_tanimoto_ok_rate     = {summary['pooled_tanimoto_ok_rate']:.4f} "
        f"({summary['total_tanimoto_ok']}/{summary['total_candidates']})",
        f"pooled_sa_ok_rate           = {summary['pooled_sa_ok_rate']:.4f} "
        f"({summary['total_sa_ok']}/{summary['total_candidates']})",
        f"pooled_success_no_tan_rate  = {summary['pooled_success_no_tan_rate']:.4f} "
        f"({summary['total_success_no_tan']}/{summary['total_candidates']})",
        f"analogs_with_success_no_tan = "
        f"{summary['analogs_with_success_no_tan']}/{summary['n_analogs']}",
        "",
        "--- Modo B: best por utilidade conjunta (produto) ---",
    ]
    bu = summary["best_utility"]
    lines.append(
        f"{'best_utility':20s} = {bu['mean']:.4f} ± {bu['std']:.4f}  "
        f"(n_def={bu['n_defined']})"
    )
    for col in _MODE_B_FLAG_COLS:
        s = summary[col]
        lines.append(
            f"{col:20s} = {s['mean']:.4f}  (fração; n_def={s['n_defined']})"
        )
    lines += [
        f"analogs_best_success         = "
        f"{summary['analogs_best_success']}/{summary['n_analogs']}",
        f"analogs_best_success_no_tan  = "
        f"{summary['analogs_best_success_no_tan']}/{summary['n_analogs']}",
    ]
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# CLI: avaliar um CSV de candidatos gerados por QUALQUER método (RAUL/REINVENT4/DrugEx)
# ---------------------------------------------------------------------------
def load_candidates_from_csv(
    candidates_csv: str,
    *,
    seed_col: str = "seed_smiles",
    candidate_col: str = "final_smiles",
) -> dict[str, list[str]]:
    """Lê um CSV (uma linha por candidato) e monta {semente: [candidatos]}.

    O CSV deve conter ao menos as colunas ``seed_col`` e ``candidate_col``.
    A ordem das linhas é preservada por semente.
    """
    df = pd.read_csv(candidates_csv)
    if seed_col not in df.columns or candidate_col not in df.columns:
        raise ValueError(
            f"CSV deve conter colunas '{seed_col}' e '{candidate_col}'. "
            f"Colunas encontradas: {list(df.columns)}"
        )
    generated: dict[str, list[str]] = {}
    for seed, cand in zip(df[seed_col].astype(str), df[candidate_col].astype(str)):
        generated.setdefault(seed, []).append(cand)
    return generated


def _load_train_canonical(train_csv: str) -> set[str]:
    """Conjunto de SMILES canônicos do TRN (para novidade). Reusa getSmilesFromFile."""
    from Services.load_files_smiles import getSmilesFromFile

    return {c for c in (canonical_smiles(s) for s in getSmilesFromFile(train_csv)) if c}


def _parse_args(argv=None):
    import argparse

    p = argparse.ArgumentParser(
        description="Métricas method-agnostic de geração (RAUL/REINVENT4/DrugEx)."
    )
    p.add_argument("--candidates_csv", required=True,
                   help="CSV com colunas seed_smiles, final_smiles (1 linha/candidato).")
    p.add_argument("--train_csv", required=True, help="TRN para checagem de novidade.")
    p.add_argument("--seed_col", default="seed_smiles")
    p.add_argument("--candidate_col", default="final_smiles")
    p.add_argument("--output_dir", required=True)
    p.add_argument("--output_prefix", default="metrics")
    p.add_argument("--logp_min", type=float, default=DEFAULT_LOGP_MIN)
    p.add_argument("--logp_max", type=float, default=DEFAULT_LOGP_MAX)
    p.add_argument("--qed_threshold", type=float, default=DEFAULT_QED_THRESHOLD)
    p.add_argument("--tanimoto_threshold", type=float, default=DEFAULT_TANIMOTO_THRESHOLD)
    p.add_argument("--sa_max", type=float, default=DEFAULT_SA_MAX)
    p.add_argument("--m_logp", type=float, default=DEFAULT_M_LOGP,
                   help="Decaimento LogP na utilidade conjunta (Modo B).")
    p.add_argument("--m_sa", type=float, default=DEFAULT_M_SA,
                   help="Decaimento SA na utilidade conjunta (Modo B).")
    return p.parse_args(argv)


def main(argv=None):
    import json

    args = _parse_args(argv)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    generated = load_candidates_from_csv(
        args.candidates_csv, seed_col=args.seed_col, candidate_col=args.candidate_col
    )
    train_canonical = _load_train_canonical(args.train_csv)

    per_analog, summary = compute_generation_metrics(
        generated, train_canonical,
        logp_min=args.logp_min, logp_max=args.logp_max,
        qed_threshold=args.qed_threshold, tanimoto_threshold=args.tanimoto_threshold,
        sa_max=args.sa_max, m_logp=args.m_logp, m_sa=args.m_sa,
    )

    per_analog_path = out_dir / f"{args.output_prefix}_per_analog.csv"
    summary_path = out_dir / f"{args.output_prefix}_summary.json"
    per_analog.to_csv(per_analog_path, index=False)
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False),
                            encoding="utf-8")

    print("=" * 60)
    print(f"candidates_csv = {args.candidates_csv}")
    print(f"train_csv      = {args.train_csv} (n_canonical={len(train_canonical)})")
    print(f"n_analogs      = {len(per_analog)}")
    print("=" * 60)
    print(summary_to_text(summary))
    print()
    print(f"per_analog CSV : {per_analog_path}")
    print(f"summary JSON   : {summary_path}")
    return per_analog, summary


if __name__ == "__main__":
    main()
