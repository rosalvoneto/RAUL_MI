"""
Diagnóstico de vazamento de scaffold (Bemis-Murcko) no random split estratificado
por LogP usado no RAUL, e simulação de um scaffold-split estratificado (Low/High
LogP) sem alterar os folds já existentes do paper.

Parte 1: mede overlap de scaffolds entre TRN e TST do fold atual.
Parte 2: reconstrói o pool do fold, simula scaffold-split por subgrupo LogP e
compara as mesmas métricas (leakage deve ser 0 por construção).

Uso:
  python Evaluation/scaffold_split_diagnostic.py \\
    --dataset zinc --fold 1 \\
    --trn_csv dataset/CV-5/Zinc_1000_TRN_fold1.csv \\
    --tst_csv dataset/CV-5/Zinc_1000_TST_fold1.csv \\
    --output_report Evaluation/results/scaffold_diag_zinc_fold1.txt
"""

from __future__ import annotations

import argparse
import csv
import math
import os
import sys
from collections import defaultdict
from dataclasses import dataclass
from typing import Any

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from rdkit import Chem
from rdkit.Chem import Crippen
from rdkit.Chem.Scaffolds import MurckoScaffold

# Limiares do paper (curadoria): Low / High LogP por dataset
LOGP_THRESHOLDS = {
    "zinc": {
        "low": (0.8, 2.0),
        "high": (3.0, 4.2),
    },
    "dopamine": {
        "low": (-0.44, 2.0),
        "high": (3.0, 5.3),
    },
}


@dataclass
class MolRecord:
    smiles: str
    smiles_canonical: str
    logp: float
    heavy_atoms: int
    scaffold: str
    group: str  # "low" | "high" | "other"


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Diagnostica vazamento de scaffold no random split atual e simula "
            "um scaffold-split estratificado por grupo LogP (sem alterar folds)."
        )
    )
    parser.add_argument(
        "--dataset",
        required=True,
        choices=["zinc", "dopamine"],
        help="Dataset (define limiares Low/High LogP do paper).",
    )
    parser.add_argument(
        "--fold",
        required=True,
        type=int,
        help="Índice do fold random-split existente a comparar.",
    )
    parser.add_argument(
        "--trn_csv",
        required=True,
        help="Path do CSV de treino do fold (ex: dataset/CV-5/Zinc_1000_TRN_fold1.csv).",
    )
    parser.add_argument(
        "--tst_csv",
        required=True,
        help="Path do CSV de teste do fold (ex: dataset/CV-5/Zinc_1000_TST_fold1.csv).",
    )
    parser.add_argument(
        "--output_report",
        required=True,
        help="Path do relatório comparativo (texto). Um CSV de métricas é gerado ao lado.",
    )
    return parser.parse_args(argv)


def canonical_smiles(smiles: str) -> str | None:
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    return Chem.MolToSmiles(mol, canonical=True)


def compute_logp(smiles: str) -> float | None:
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    return float(Crippen.MolLogP(mol))


def compute_heavy_atoms(smiles: str) -> int | None:
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    return int(mol.GetNumHeavyAtoms())


def murcko_scaffold_smiles(smiles: str) -> str | None:
    """
    Scaffold Bemis-Murcko canônico.
    Moléculas sem scaffold de anel recebem um id singleton baseado no SMILES
    canônico (evita agrupar todas as cadeias acíclicas no mesmo bucket vazio).
    """
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    scaf = MurckoScaffold.GetScaffoldForMol(mol)
    scaf_smi = Chem.MolToSmiles(scaf, canonical=True) if scaf is not None else ""
    if not scaf_smi:
        can = Chem.MolToSmiles(mol, canonical=True)
        return f"__NOSCAF__:{can}"
    return scaf_smi


def classify_logp_group(logp: float, dataset: str) -> str:
    low_lo, low_hi = LOGP_THRESHOLDS[dataset]["low"]
    high_lo, high_hi = LOGP_THRESHOLDS[dataset]["high"]
    if low_lo < logp < low_hi:
        return "low"
    if high_lo < logp < high_hi:
        return "high"
    return "other"


def load_molecules_from_csv(path: str, dataset: str) -> list[MolRecord]:
    """Carrega SMILES (+ LogP se existir) e anota scaffold / heavy atoms / grupo."""
    df_rows: list[dict[str, Any]] = []
    with open(path, "r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        fieldnames = [c.strip() for c in (reader.fieldnames or [])]
        has_logp = any(c.lower() == "logp" for c in fieldnames)
        smiles_col = fieldnames[-1] if fieldnames else "SMILES"
        logp_col = next((c for c in fieldnames if c.lower() == "logp"), None)
        for row in reader:
            raw = str(row.get(smiles_col, "")).strip()
            if not raw:
                continue
            logp_val = None
            if has_logp and logp_col is not None:
                try:
                    logp_val = float(row[logp_col])
                except (TypeError, ValueError):
                    logp_val = None
            df_rows.append({"smiles": raw, "logp": logp_val})

    records: list[MolRecord] = []
    for item in df_rows:
        can = canonical_smiles(item["smiles"])
        if can is None:
            continue
        logp = item["logp"]
        if logp is None or (isinstance(logp, float) and math.isnan(logp)):
            logp = compute_logp(can)
        if logp is None:
            continue
        heavy = compute_heavy_atoms(can)
        if heavy is None:
            continue
        scaf = murcko_scaffold_smiles(can)
        if scaf is None:
            continue
        records.append(
            MolRecord(
                smiles=item["smiles"],
                smiles_canonical=can,
                logp=float(logp),
                heavy_atoms=heavy,
                scaffold=scaf,
                group=classify_logp_group(float(logp), dataset),
            )
        )
    return records


def dedupe_by_canonical(records: list[MolRecord]) -> list[MolRecord]:
    seen: set[str] = set()
    out: list[MolRecord] = []
    for r in records:
        if r.smiles_canonical in seen:
            continue
        seen.add(r.smiles_canonical)
        out.append(r)
    return out


def scaffold_set(records: list[MolRecord]) -> set[str]:
    return {r.scaffold for r in records}


def mean_std(values: list[float]) -> tuple[float, float]:
    if not values:
        return float("nan"), float("nan")
    n = len(values)
    mu = sum(values) / n
    if n < 2:
        return mu, 0.0
    var = sum((x - mu) ** 2 for x in values) / (n - 1)
    return mu, math.sqrt(var)


def group_counts(records: list[MolRecord]) -> dict[str, int]:
    counts = {"low": 0, "high": 0, "other": 0}
    for r in records:
        counts[r.group] = counts.get(r.group, 0) + 1
    return counts


def analyze_split(trn: list[MolRecord], tst: list[MolRecord]) -> dict[str, Any]:
    scaf_trn = scaffold_set(trn)
    scaf_tst = scaffold_set(tst)
    leaked = scaf_trn & scaf_tst
    unique_all = scaf_trn | scaf_tst
    n_unique = len(unique_all)
    leak_pct = (100.0 * len(leaked) / n_unique) if n_unique else 0.0

    trn_logp = [r.logp for r in trn]
    tst_logp = [r.logp for r in tst]
    trn_ha = [float(r.heavy_atoms) for r in trn]
    tst_ha = [float(r.heavy_atoms) for r in tst]
    trn_g = group_counts(trn)
    tst_g = group_counts(tst)

    def frac(g: dict[str, int], key: str, n: int) -> float:
        return (100.0 * g.get(key, 0) / n) if n else 0.0

    trn_logp_mu, trn_logp_sd = mean_std(trn_logp)
    tst_logp_mu, tst_logp_sd = mean_std(tst_logp)
    trn_ha_mu, trn_ha_sd = mean_std(trn_ha)
    tst_ha_mu, tst_ha_sd = mean_std(tst_ha)

    return {
        "n_trn": len(trn),
        "n_tst": len(tst),
        "n_scaffold_trn": len(scaf_trn),
        "n_scaffold_tst": len(scaf_tst),
        "n_scaffold_unique": n_unique,
        "n_scaffold_leaked": len(leaked),
        "scaffold_leakage_pct": leak_pct,
        "trn_logp_mean": trn_logp_mu,
        "trn_logp_std": trn_logp_sd,
        "tst_logp_mean": tst_logp_mu,
        "tst_logp_std": tst_logp_sd,
        "trn_heavy_mean": trn_ha_mu,
        "trn_heavy_std": trn_ha_sd,
        "tst_heavy_mean": tst_ha_mu,
        "tst_heavy_std": tst_ha_sd,
        "trn_low": trn_g["low"],
        "trn_high": trn_g["high"],
        "trn_other": trn_g["other"],
        "tst_low": tst_g["low"],
        "tst_high": tst_g["high"],
        "tst_other": tst_g["other"],
        "trn_low_pct": frac(trn_g, "low", len(trn)),
        "trn_high_pct": frac(trn_g, "high", len(trn)),
        "tst_low_pct": frac(tst_g, "low", len(tst)),
        "tst_high_pct": frac(tst_g, "high", len(tst)),
    }


def largest_scaffold_group_size(records: list[MolRecord]) -> tuple[int, str]:
    buckets: dict[str, int] = defaultdict(int)
    for r in records:
        buckets[r.scaffold] += 1
    if not buckets:
        return 0, ""
    scaf, size = max(buckets.items(), key=lambda kv: kv[1])
    return size, scaf


def scaffold_split_subgroup(
    records: list[MolRecord], target_test_ratio: float
) -> tuple[list[MolRecord], list[MolRecord]]:
    """
    Distribui grupos inteiros de scaffold entre TRN/TST com heurística gulosa:
    ordena por tamanho decrescente e aloca cada grupo ao split que deixa a
    proporção de teste mais próxima do alvo.
    """
    if not records:
        return [], []

    by_scaf: dict[str, list[MolRecord]] = defaultdict(list)
    for r in records:
        by_scaf[r.scaffold].append(r)

    groups = sorted(by_scaf.values(), key=len, reverse=True)
    return _greedy_assign_groups(groups, target_test_ratio)


def _greedy_assign_groups(
    groups: list[list[MolRecord]], target_test_ratio: float
) -> tuple[list[MolRecord], list[MolRecord]]:
    if not groups:
        return [], []

    n_total = sum(len(g) for g in groups)
    target_test_n = int(round(n_total * target_test_ratio))
    if n_total >= 2:
        target_test_n = min(max(1, target_test_n), n_total - 1)

    trn: list[MolRecord] = []
    tst: list[MolRecord] = []

    for group in groups:
        g = len(group)
        if len(tst) >= target_test_n:
            trn.extend(group)
            continue

        n_now = len(trn) + len(tst)
        remaining_after = n_total - (n_now + g)
        would_overshoot = (len(tst) + g) > target_test_n and len(tst) > 0
        if would_overshoot and (len(tst) + g - target_test_n) > (target_test_n - len(tst)):
            if remaining_after + len(tst) >= target_test_n or len(tst) == 0:
                trn.extend(group)
                continue

        ratio_if_tst = (len(tst) + g) / (n_now + g)
        ratio_if_trn = len(tst) / (n_now + g) if (n_now + g) else 0.0
        err_tst = abs(ratio_if_tst - target_test_ratio)
        err_trn = abs(ratio_if_trn - target_test_ratio)

        if err_tst < err_trn:
            tst.extend(group)
        elif err_trn < err_tst:
            trn.extend(group)
        else:
            test_deficit = target_test_n - len(tst)
            train_deficit = (n_total - target_test_n) - len(trn)
            if test_deficit >= train_deficit:
                tst.extend(group)
            else:
                trn.extend(group)

    return trn, tst


def simulate_stratified_scaffold_split(
    pool: list[MolRecord], n_trn_orig: int, n_tst_orig: int
) -> tuple[list[MolRecord], list[MolRecord], dict[str, Any]]:
    """
    Scaffold-split estratificado por Low/High LogP com leakage GLOBAL = 0.

    Scaffolds exclusivos de Low (ou de High) são particionados dentro do subgrupo.
    Scaffolds que aparecem nos dois subgrupos são tratados como um único bloco
    (todas as moléculas Low+High daquele scaffold), evitando TRN∩TST ≠ ∅ ao
    combinar os splits — caso típico de anéis aromáticos comuns (ex.: c1ccccc1).
    """
    n_total_orig = n_trn_orig + n_tst_orig
    target_test_ratio = (n_tst_orig / n_total_orig) if n_total_orig else 0.2

    low = [r for r in pool if r.group == "low"]
    high = [r for r in pool if r.group == "high"]
    other = [r for r in pool if r.group == "other"]

    low_scafs = {r.scaffold for r in low}
    high_scafs = {r.scaffold for r in high}
    shared_scafs = low_scafs & high_scafs

    low_only = [r for r in low if r.scaffold not in shared_scafs]
    high_only = [r for r in high if r.scaffold not in shared_scafs]
    shared_mols = [r for r in pool if r.scaffold in shared_scafs and r.group in ("low", "high")]

    # Alvos de teste por subgrupo (proporção do fold original)
    low_target_test_n = int(round(len(low) * target_test_ratio)) if low else 0
    high_target_test_n = int(round(len(high) * target_test_ratio)) if high else 0
    if len(low) >= 2:
        low_target_test_n = min(max(1, low_target_test_n), len(low) - 1)
    if len(high) >= 2:
        high_target_test_n = min(max(1, high_target_test_n), len(high) - 1)

    # 1) Particiona scaffolds exclusivos dentro de cada subgrupo
    low_trn, low_tst = scaffold_split_subgroup(low_only, target_test_ratio)
    high_trn, high_tst = scaffold_split_subgroup(high_only, target_test_ratio)

    # 2) Blocos compartilhados: moléculas Low+High do mesmo scaffold juntas
    shared_groups: dict[str, list[MolRecord]] = defaultdict(list)
    for r in shared_mols:
        shared_groups[r.scaffold].append(r)
    shared_blocks = sorted(shared_groups.values(), key=len, reverse=True)

    # Aloca blocos compartilhados tentando aproximar os alvos Low/High de teste
    for block in shared_blocks:
        n_low_block = sum(1 for r in block if r.group == "low")
        n_high_block = sum(1 for r in block if r.group == "high")

        low_tst_now = sum(1 for r in low_tst if r.group == "low")
        high_tst_now = sum(1 for r in high_tst if r.group == "high")
        low_trn_now = sum(1 for r in low_trn if r.group == "low")
        high_trn_now = sum(1 for r in high_trn if r.group == "high")

        # Déficit relativo aos alvos de teste por subgrupo
        low_test_deficit = low_target_test_n - low_tst_now
        high_test_deficit = high_target_test_n - high_tst_now
        # Também considera se treino ainda precisa de moléculas
        low_train_need = (len(low) - low_target_test_n) - low_trn_now
        high_train_need = (len(high) - high_target_test_n) - high_trn_now

        score_if_test = low_test_deficit * n_low_block + high_test_deficit * n_high_block
        score_if_train = low_train_need * n_low_block + high_train_need * n_high_block

        # Preferir o lado com maior "necessidade" ponderada; empate → teste se ainda
        # abaixo do alvo global de teste
        assign_to_test = score_if_test > score_if_train
        if score_if_test == score_if_train:
            n_tst_now = len(low_tst) + len(high_tst)
            n_now = n_tst_now + len(low_trn) + len(high_trn)
            assign_to_test = (n_tst_now / max(1, n_now + len(block))) < target_test_ratio

        if assign_to_test:
            for r in block:
                if r.group == "low":
                    low_tst.append(r)
                else:
                    high_tst.append(r)
        else:
            for r in block:
                if r.group == "low":
                    low_trn.append(r)
                else:
                    high_trn.append(r)

    trn = low_trn + high_trn
    tst = low_tst + high_tst

    low_max_size, low_max_scaf = largest_scaffold_group_size(low)
    high_max_size, high_max_scaf = largest_scaffold_group_size(high)

    meta = {
        "n_pool": len(pool),
        "n_low": len(low),
        "n_high": len(high),
        "n_other_excluded": len(other),
        "n_shared_scaffolds": len(shared_scafs),
        "target_test_ratio": target_test_ratio,
        "low_largest_scaffold_size": low_max_size,
        "low_largest_scaffold": low_max_scaf,
        "high_largest_scaffold_size": high_max_size,
        "high_largest_scaffold": high_max_scaf,
        "sim_n_trn": len(trn),
        "sim_n_tst": len(tst),
    }
    return trn, tst, meta


def recommendation_from_leakage(leak_pct: float) -> str:
    if leak_pct > 15.0:
        return (
            "Recomendação: leakage > 15%. Vale a pena gerar folds scaffold-split "
            "reais para validação adicional (o random split atual pode superestimar "
            "generalização por compartilhar scaffolds entre TRN e TST)."
        )
    if leak_pct < 5.0:
        return (
            "Recomendação: leakage < 5%. O random split atual já é razoavelmente "
            "robusto quanto a vazamento de scaffold; um scaffold-split adicional "
            "é opcional para checagem de sensibilidade."
        )
    return (
        "Recomendação: leakage entre 5% e 15%. Há overlap moderado de scaffolds; "
        "considerar um experimento de sensibilidade com scaffold-split estratificado "
        "para confirmar se as conclusões do paper se mantêm."
    )


def fmt(x: float, digits: int = 4) -> str:
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return "NA"
    return f"{x:.{digits}f}"


def build_report_text(
    dataset: str,
    fold: int,
    trn_csv: str,
    tst_csv: str,
    random_metrics: dict[str, Any],
    sim_metrics: dict[str, Any],
    sim_meta: dict[str, Any],
) -> str:
    thr = LOGP_THRESHOLDS[dataset]
    low_lo, low_hi = thr["low"]
    high_lo, high_hi = thr["high"]
    leak = random_metrics["scaffold_leakage_pct"]
    lines = [
        "=" * 72,
        "SCAFFOLD SPLIT DIAGNOSTIC REPORT",
        "=" * 72,
        f"Dataset: {dataset}",
        f"Fold (random split atual): {fold}",
        f"TRN CSV: {trn_csv}",
        f"TST CSV: {tst_csv}",
        f"Limiares LogP Low:  ({low_lo}, {low_hi})",
        f"Limiares LogP High: ({high_lo}, {high_hi})",
        "",
        "-" * 72,
        "PARTE 1 — Random Split ATUAL",
        "-" * 72,
        f"N TRN / TST: {random_metrics['n_trn']} / {random_metrics['n_tst']}",
        f"Scaffolds únicos (união): {random_metrics['n_scaffold_unique']}",
        f"Scaffolds só TRN: {random_metrics['n_scaffold_trn']}",
        f"Scaffolds só TST: {random_metrics['n_scaffold_tst']}",
        f"Scaffolds em TRN ∩ TST (vazamento): {random_metrics['n_scaffold_leaked']}",
        f"Scaffold leakage: {fmt(random_metrics['scaffold_leakage_pct'], 2)}%",
        "",
        "LogP (média ± desvio):",
        f"  TRN: {fmt(random_metrics['trn_logp_mean'])} ± {fmt(random_metrics['trn_logp_std'])}",
        f"  TST: {fmt(random_metrics['tst_logp_mean'])} ± {fmt(random_metrics['tst_logp_std'])}",
        "Heavy atoms (média ± desvio):",
        f"  TRN: {fmt(random_metrics['trn_heavy_mean'])} ± {fmt(random_metrics['trn_heavy_std'])}",
        f"  TST: {fmt(random_metrics['tst_heavy_mean'])} ± {fmt(random_metrics['tst_heavy_std'])}",
        "Proporção Low / High LogP:",
        (
            f"  TRN: Low={random_metrics['trn_low']} "
            f"({fmt(random_metrics['trn_low_pct'], 2)}%) | "
            f"High={random_metrics['trn_high']} "
            f"({fmt(random_metrics['trn_high_pct'], 2)}%) | "
            f"other={random_metrics['trn_other']}"
        ),
        (
            f"  TST: Low={random_metrics['tst_low']} "
            f"({fmt(random_metrics['tst_low_pct'], 2)}%) | "
            f"High={random_metrics['tst_high']} "
            f"({fmt(random_metrics['tst_high_pct'], 2)}%) | "
            f"other={random_metrics['tst_other']}"
        ),
        "",
        "-" * 72,
        "PARTE 2 — Scaffold-Split Estratificado (SIMULADO)",
        "-" * 72,
        f"Pool deduplicado (TRN∪TST): {sim_meta['n_pool']}",
        f"Subgrupo Low / High / other excluído: "
        f"{sim_meta['n_low']} / {sim_meta['n_high']} / {sim_meta['n_other_excluded']}",
        f"Scaffolds compartilhados entre Low e High: {sim_meta.get('n_shared_scaffolds', 'NA')}",
        f"Proporção-alvo de teste (do fold original): {fmt(100*sim_meta['target_test_ratio'], 2)}%",
        f"N TRN / TST simulados: {sim_meta['sim_n_trn']} / {sim_meta['sim_n_tst']}",
        f"Maior grupo de scaffold (Low): size={sim_meta['low_largest_scaffold_size']} "
        f"id={sim_meta['low_largest_scaffold'][:80]}",
        f"Maior grupo de scaffold (High): size={sim_meta['high_largest_scaffold_size']} "
        f"id={sim_meta['high_largest_scaffold'][:80]}",
        "",
        f"Scaffolds únicos (união): {sim_metrics['n_scaffold_unique']}",
        f"Scaffolds em TRN ∩ TST (vazamento): {sim_metrics['n_scaffold_leaked']}",
        f"Scaffold leakage: {fmt(sim_metrics['scaffold_leakage_pct'], 2)}%  "
        "(esperado 0 por construção)",
        "",
        "LogP (média ± desvio):",
        f"  TRN: {fmt(sim_metrics['trn_logp_mean'])} ± {fmt(sim_metrics['trn_logp_std'])}",
        f"  TST: {fmt(sim_metrics['tst_logp_mean'])} ± {fmt(sim_metrics['tst_logp_std'])}",
        "Heavy atoms (média ± desvio):",
        f"  TRN: {fmt(sim_metrics['trn_heavy_mean'])} ± {fmt(sim_metrics['trn_heavy_std'])}",
        f"  TST: {fmt(sim_metrics['tst_heavy_mean'])} ± {fmt(sim_metrics['tst_heavy_std'])}",
        "Proporção Low / High LogP:",
        (
            f"  TRN: Low={sim_metrics['trn_low']} "
            f"({fmt(sim_metrics['trn_low_pct'], 2)}%) | "
            f"High={sim_metrics['trn_high']} "
            f"({fmt(sim_metrics['trn_high_pct'], 2)}%) | "
            f"other={sim_metrics['trn_other']}"
        ),
        (
            f"  TST: Low={sim_metrics['tst_low']} "
            f"({fmt(sim_metrics['tst_low_pct'], 2)}%) | "
            f"High={sim_metrics['tst_high']} "
            f"({fmt(sim_metrics['tst_high_pct'], 2)}%) | "
            f"other={sim_metrics['tst_other']}"
        ),
        "",
        "-" * 72,
        "COMPARAÇÃO LADO A LADO",
        "-" * 72,
        (
            f"{'Métrica':<32} {'Random Split':>16} {'Scaffold-Split':>16}"
        ),
        (
            f"{'N TRN':<32} {random_metrics['n_trn']:>16} {sim_metrics['n_trn']:>16}"
        ),
        (
            f"{'N TST':<32} {random_metrics['n_tst']:>16} {sim_metrics['n_tst']:>16}"
        ),
        (
            f"{'Scaffold leakage (%)':<32} "
            f"{fmt(random_metrics['scaffold_leakage_pct'], 2):>16} "
            f"{fmt(sim_metrics['scaffold_leakage_pct'], 2):>16}"
        ),
        (
            f"{'TRN Low %':<32} "
            f"{fmt(random_metrics['trn_low_pct'], 2):>16} "
            f"{fmt(sim_metrics['trn_low_pct'], 2):>16}"
        ),
        (
            f"{'TRN High %':<32} "
            f"{fmt(random_metrics['trn_high_pct'], 2):>16} "
            f"{fmt(sim_metrics['trn_high_pct'], 2):>16}"
        ),
        (
            f"{'TST Low %':<32} "
            f"{fmt(random_metrics['tst_low_pct'], 2):>16} "
            f"{fmt(sim_metrics['tst_low_pct'], 2):>16}"
        ),
        (
            f"{'TST High %':<32} "
            f"{fmt(random_metrics['tst_high_pct'], 2):>16} "
            f"{fmt(sim_metrics['tst_high_pct'], 2):>16}"
        ),
        (
            f"{'TRN LogP mean':<32} "
            f"{fmt(random_metrics['trn_logp_mean']):>16} "
            f"{fmt(sim_metrics['trn_logp_mean']):>16}"
        ),
        (
            f"{'TST LogP mean':<32} "
            f"{fmt(random_metrics['tst_logp_mean']):>16} "
            f"{fmt(sim_metrics['tst_logp_mean']):>16}"
        ),
        "",
        "-" * 72,
        "CONCLUSÃO",
        "-" * 72,
        (
            f"scaffold leakage detectado: {fmt(leak, 2)}% dos scaffolds do fold "
            f"atual aparecem em treino E teste"
        ),
        recommendation_from_leakage(leak),
        "=" * 72,
    ]
    return "\n".join(lines) + "\n"


def write_metrics_csv(
    path: str,
    dataset: str,
    fold: int,
    random_metrics: dict[str, Any],
    sim_metrics: dict[str, Any],
    sim_meta: dict[str, Any],
) -> None:
    rows = [
        {"split_type": "random_current", **{k: random_metrics[k] for k in random_metrics}},
        {"split_type": "scaffold_stratified_simulated", **{k: sim_metrics[k] for k in sim_metrics}},
    ]
    # Anexa meta do simulado na segunda linha (colunas extras)
    for k, v in sim_meta.items():
        rows[1][f"meta_{k}"] = v
        rows[0].setdefault(f"meta_{k}", "")

    fieldnames = ["dataset", "fold", "split_type"] + sorted(
        {k for r in rows for k in r.keys() if k != "split_type"}
    )
    os.makedirs(os.path.dirname(os.path.abspath(path)) or ".", exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for r in rows:
            out = {"dataset": dataset, "fold": fold, **r}
            writer.writerow(out)


def metrics_csv_path(report_path: str) -> str:
    root, ext = os.path.splitext(report_path)
    if ext.lower() == ".csv":
        return report_path.replace(".csv", "_metrics.csv")
    return root + "_metrics.csv"


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)

    trn = load_molecules_from_csv(args.trn_csv, args.dataset)
    tst = load_molecules_from_csv(args.tst_csv, args.dataset)
    if not trn or not tst:
        raise SystemExit("Falha ao carregar TRN/TST (listas vazias ou SMILES inválidos).")

    random_metrics = analyze_split(trn, tst)

    pool = dedupe_by_canonical(trn + tst)
    sim_trn, sim_tst, sim_meta = simulate_stratified_scaffold_split(
        pool, n_trn_orig=len(trn), n_tst_orig=len(tst)
    )
    sim_metrics = analyze_split(sim_trn, sim_tst)

    report = build_report_text(
        dataset=args.dataset,
        fold=args.fold,
        trn_csv=args.trn_csv,
        tst_csv=args.tst_csv,
        random_metrics=random_metrics,
        sim_metrics=sim_metrics,
        sim_meta=sim_meta,
    )

    os.makedirs(os.path.dirname(os.path.abspath(args.output_report)) or ".", exist_ok=True)
    with open(args.output_report, "w", encoding="utf-8") as f:
        f.write(report)

    csv_path = metrics_csv_path(args.output_report)
    write_metrics_csv(
        csv_path, args.dataset, args.fold, random_metrics, sim_metrics, sim_meta
    )

    # Console: conclusão automática
    print(report)
    print(f"Relatório salvo em: {args.output_report}")
    print(f"Métricas CSV salvas em: {csv_path}")


if __name__ == "__main__":
    main()
