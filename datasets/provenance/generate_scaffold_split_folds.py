"""
Gera folds de cross-validation com scaffold-split estratificado por LogP
(Low/High), reaproveitando a lógica validada de blocos indivisíveis de
Evaluation/scaffold_split_diagnostic.py (scaffolds compartilhados Low∩High
como bloco único → leakage global zero).

NÃO altera nem sobrescreve os folds random-split existentes (CV-5 / CV-5_Dopamine).
Escreve apenas em pastas novas e paralelas, com fail-safe: se o diretório de
saída já existir e contiver arquivos, a execução é abortada.

Uso:
  python Evaluation/generate_scaffold_split_folds.py \\
    --dataset zinc \\
    --pool_trn_csv dataset/CV-5/Zinc_1000_TRN_fold1.csv \\
    --pool_tst_csv dataset/CV-5/Zinc_1000_TST_fold1.csv \\
    --output_dir dataset/CV-5-ScaffoldSplit-v2/ \\
    --n_folds 5 \\
    --max_block_size_ratio 1.0

  python Evaluation/generate_scaffold_split_folds.py \\
    --dataset dopamine \\
    --pool_trn_csv dataset/CV-5_Dopamine/Dopamine_100_ok_TRN_fold1.csv \\
    --pool_tst_csv dataset/CV-5_Dopamine/Dopamine_100_ok_TST_fold1.csv \\
    --output_dir dataset/CV-5_Dopamine-ScaffoldSplit/ \\
    --n_folds 5
"""

from __future__ import annotations

import argparse
import csv
import math
import os
import sys
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Any

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_EVAL_DIR = os.path.dirname(os.path.abspath(__file__))
for _p in (_REPO_ROOT, _EVAL_DIR):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import scaffold_split_diagnostic as ssd

# Tamanhos curados esperados do pool (checagem de integridade)
EXPECTED_POOL_SIZE = {
    "zinc": 1000,
    "dopamine": 200,
}

# Prefixo de arquivos de saída (mesma convenção dos originais)
FILE_PREFIX = {
    "zinc": "Zinc_1000",
    "dopamine": "Dopamine",
}

BALANCE_TOLERANCE_PP_DEFAULT = 5.0


@dataclass
class PoolMol:
    """Molécula do pool com metadados + linha CSV original preservada."""

    smiles: str
    smiles_canonical: str
    logp: float
    heavy_atoms: int
    scaffold: str
    group: str
    row: dict[str, str] = field(default_factory=dict)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Gera folds CV scaffold-split estratificados (Low/High LogP) em "
            "pasta nova, sem tocar nos folds random-split existentes."
        )
    )
    parser.add_argument(
        "--dataset",
        required=True,
        choices=["zinc", "dopamine"],
        help="Dataset (limiares LogP e tamanho esperado do pool).",
    )
    parser.add_argument(
        "--pool_trn_csv",
        required=True,
        help="CSV TRN de um fold de referência (para reconstituir o pool).",
    )
    parser.add_argument(
        "--pool_tst_csv",
        required=True,
        help="CSV TST do mesmo fold de referência.",
    )
    parser.add_argument(
        "--output_dir",
        required=True,
        help="Pasta NOVA de saída (ex: dataset/CV-5-ScaffoldSplit/).",
    )
    parser.add_argument(
        "--n_folds",
        type=int,
        default=5,
        help="Número de folds CV (default: 5).",
    )
    parser.add_argument(
        "--test_size_per_fold",
        type=int,
        default=None,
        help=(
            "Tamanho alvo de TST por fold. Default: nº de linhas de --pool_tst_csv "
            "(200 ZINC / 40 Dopamine nos folds originais)."
        ),
    )
    parser.add_argument(
        "--expected_pool_size",
        type=int,
        default=None,
        help="Tamanho esperado do pool deduplicado (default: 1000 zinc / 200 dopamine).",
    )
    parser.add_argument(
        "--balance_tolerance_pp",
        type=float,
        default=BALANCE_TOLERANCE_PP_DEFAULT,
        help="Tolerância em pontos percentuais para Low/High vs fold original (default: 5).",
    )
    parser.add_argument(
        "--original_folds_dir",
        default=None,
        help=(
            "Diretório dos folds random-split originais para comparação de proporções. "
            "Default: diretório de --pool_trn_csv."
        ),
    )
    parser.add_argument(
        "--max_block_size_ratio",
        type=float,
        default=1.0,
        help=(
            "Exclui da rotação de teste blocos com tamanho > "
            "test_size_per_fold * max_block_size_ratio (default: 1.0). "
            "Blocos excluídos ficam sempre no TRN de todos os folds."
        ),
    )
    return parser.parse_args(argv)


def abort(msg: str) -> None:
    print(f"\nERRO (abortando, nenhum arquivo foi escrito): {msg}", file=sys.stderr)
    raise SystemExit(1)


def assert_output_dir_safe(output_dir: str) -> None:
    """
    REGRA DE OURO: se o diretório existe e já tem arquivos, abortar.
    Nunca sobrescrever dados existentes.
    """
    path = os.path.abspath(output_dir)
    if os.path.exists(path):
        if not os.path.isdir(path):
            abort(f"--output_dir existe mas não é diretório: {path}")
        existing = [n for n in os.listdir(path) if not n.startswith(".")]
        if existing:
            abort(
                f"--output_dir já existe e contém {len(existing)} item(ns): {path}\n"
                f"  Exemplos: {existing[:5]}\n"
                f"  Remova/renomeie a pasta manualmente se quiser regenerar. "
                f"Nada foi sobrescrito."
            )
        print(f"OK: --output_dir existe e está vazio: {path}")
    else:
        print(f"OK: --output_dir ainda não existe (será criado): {path}")


def inspect_csv_schema(path: str) -> list[str]:
    with open(path, "r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        if not reader.fieldnames:
            abort(f"CSV sem cabeçalho: {path}")
        return [c.strip() for c in reader.fieldnames]


def load_pool_rows(
    trn_csv: str, tst_csv: str, dataset: str
) -> tuple[list[PoolMol], list[str]]:
    """Carrega TRN∪TST preservando schema/linhas; LogP sempre via Crippen."""
    schema_trn = inspect_csv_schema(trn_csv)
    schema_tst = inspect_csv_schema(tst_csv)
    if schema_trn != schema_tst:
        abort(
            f"Schemas TRN/TST diferem.\n  TRN: {schema_trn}\n  TST: {schema_tst}"
        )
    fieldnames = schema_trn
    smiles_col = fieldnames[-1]

    raw_rows: list[dict[str, str]] = []
    for path in (trn_csv, tst_csv):
        with open(path, "r", encoding="utf-8", newline="") as f:
            reader = csv.DictReader(f)
            for row in reader:
                # normaliza chaves (strip)
                norm = {k.strip(): (v if v is None else str(v)) for k, v in row.items()}
                smi = str(norm.get(smiles_col, "")).strip()
                if not smi:
                    continue
                norm[smiles_col] = smi
                raw_rows.append(norm)

    pool: list[PoolMol] = []
    seen: set[str] = set()
    n_invalid = 0
    for row in raw_rows:
        smi = row[smiles_col].strip()
        can = ssd.canonical_smiles(smi)
        if can is None:
            n_invalid += 1
            continue
        if can in seen:
            continue
        seen.add(can)

        # Sempre recalcular LogP (Wildman-Crippen), independente de coluna
        logp = ssd.compute_logp(can)
        if logp is None:
            n_invalid += 1
            continue
        heavy = ssd.compute_heavy_atoms(can)
        if heavy is None:
            n_invalid += 1
            continue
        scaf = ssd.murcko_scaffold_smiles(can)
        if scaf is None:
            n_invalid += 1
            continue

        group = ssd.classify_logp_group(float(logp), dataset)
        # Atualiza LogP na linha se a coluna existir
        row_out = dict(row)
        for col in fieldnames:
            if col.lower() == "logp":
                row_out[col] = f"{float(logp)}"
        row_out[smiles_col] = smi

        pool.append(
            PoolMol(
                smiles=smi,
                smiles_canonical=can,
                logp=float(logp),
                heavy_atoms=int(heavy),
                scaffold=scaf,
                group=group,
                row=row_out,
            )
        )

    if n_invalid:
        print(f"AVISO: {n_invalid} linhas inválidas ignoradas ao montar o pool.")
    return pool, fieldnames


def to_mol_records(pool: list[PoolMol]) -> list[ssd.MolRecord]:
    return [
        ssd.MolRecord(
            smiles=m.smiles,
            smiles_canonical=m.smiles_canonical,
            logp=m.logp,
            heavy_atoms=m.heavy_atoms,
            scaffold=m.scaffold,
            group=m.group,
        )
        for m in pool
    ]


def build_indivisible_blocks(pool: list[PoolMol]) -> list[list[PoolMol]]:
    """
    Blocos indivisíveis por scaffold Bemis-Murcko (id canônico).

    Todas as moléculas com o mesmo scaffold — inclusive Low+High compartilhados
    e eventuais 'other' com o mesmo scaffold — ficam no mesmo bloco. Isso
    garante leakage global zero entre TRN/TST de qualquer fold.
    """
    by_scaf: dict[str, list[PoolMol]] = defaultdict(list)
    for m in pool:
        by_scaf[m.scaffold].append(m)

    blocks = list(by_scaf.values())
    n_in_blocks = sum(len(b) for b in blocks)
    if n_in_blocks != len(pool):
        abort(
            f"Bug na montagem de blocos: {n_in_blocks} moléculas em blocos "
            f"vs {len(pool)} no pool."
        )
    return blocks


def partition_blocks_by_max_size(
    blocks: list[list[PoolMol]],
    test_size_per_fold: int,
    max_block_size_ratio: float,
) -> tuple[list[list[PoolMol]], list[list[PoolMol]], int]:
    """
    Separa blocos elegíveis para TST daqueles 'sempre treino'.

    Um bloco é excluído da rotação de teste se
    len(block) > test_size_per_fold * max_block_size_ratio.
    """
    if max_block_size_ratio <= 0:
        abort("--max_block_size_ratio deve ser > 0.")
    max_allowed = test_size_per_fold * max_block_size_ratio
    # limiar estritamente maior que: size > max_allowed
    always_train: list[list[PoolMol]] = []
    eligible: list[list[PoolMol]] = []
    for block in blocks:
        if len(block) > max_allowed:
            always_train.append(block)
        else:
            eligible.append(block)
    always_train.sort(key=len, reverse=True)
    return eligible, always_train, max_allowed


def block_scaffold_id(block: list[PoolMol]) -> str:
    """SMILES/id do scaffold do bloco (todas as mols compartilham o mesmo id)."""
    if not block:
        return ""
    return block[0].scaffold


def assign_blocks_to_folds(
    blocks: list[list[PoolMol]],
    n_folds: int,
    target_test_size: int,
) -> list[list[PoolMol]]:
    """
    Bin-packing guloso multi-way: ordena blocos por tamanho decrescente e
    aloca cada bloco ao fold cujo TST está mais abaixo do tamanho-alvo,
    com termo de balanceamento Low/High.
    """
    folds: list[list[PoolMol]] = [[] for _ in range(n_folds)]
    sizes = [0] * n_folds
    lows = [0] * n_folds
    highs = [0] * n_folds
    target_low = target_test_size // 2
    target_high = target_test_size - target_low

    ordered = sorted(blocks, key=len, reverse=True)
    for block in ordered:
        n_low = sum(1 for m in block if m.group == "low")
        n_high = sum(1 for m in block if m.group == "high")
        best_k = 0
        best_score = -1e99
        for k in range(n_folds):
            size_deficit = target_test_size - sizes[k]
            low_deficit = target_low - lows[k]
            high_deficit = target_high - highs[k]
            score = (
                float(size_deficit)
                + 0.5 * (low_deficit * n_low + high_deficit * n_high)
                - 0.01 * sizes[k]
            )
            if score > best_score:
                best_score = score
                best_k = k
        folds[best_k].extend(block)
        sizes[best_k] += len(block)
        lows[best_k] += n_low
        highs[best_k] += n_high

    return folds


def original_fold_paths(
    original_dir: str, dataset: str, fold_k: int
) -> tuple[str, str]:
    prefix = FILE_PREFIX[dataset]
    trn = os.path.join(original_dir, f"{prefix}_TRN_fold{fold_k}.csv")
    tst = os.path.join(original_dir, f"{prefix}_TST_fold{fold_k}.csv")
    return trn, tst


def load_original_proportions(
    original_dir: str, dataset: str, fold_k: int
) -> dict[str, float] | None:
    trn_path, tst_path = original_fold_paths(original_dir, dataset, fold_k)
    if not (os.path.isfile(trn_path) and os.path.isfile(tst_path)):
        return None
    trn = ssd.load_molecules_from_csv(trn_path, dataset)
    tst = ssd.load_molecules_from_csv(tst_path, dataset)
    metrics = ssd.analyze_split(trn, tst)
    return {
        "trn_low_pct": metrics["trn_low_pct"],
        "trn_high_pct": metrics["trn_high_pct"],
        "tst_low_pct": metrics["tst_low_pct"],
        "tst_high_pct": metrics["tst_high_pct"],
        "n_trn": float(metrics["n_trn"]),
        "n_tst": float(metrics["n_tst"]),
    }


def write_fold_csv(
    path: str, molecules: list[PoolMol], fieldnames: list[str]
) -> None:
    with open(path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        for m in molecules:
            row = {col: m.row.get(col, "") for col in fieldnames}
            writer.writerow(row)


def fmt(x: float, digits: int = 2) -> str:
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return "NA"
    return f"{x:.{digits}f}"


def validate_and_report(
    dataset: str,
    folds_tst: list[list[PoolMol]],
    pool: list[PoolMol],
    fieldnames: list[str],
    output_dir: str,
    original_dir: str,
    test_size_per_fold: int,
    balance_tolerance_pp: float,
    always_train_blocks: list[list[PoolMol]] | None = None,
    max_block_size_ratio: float = 1.0,
    max_allowed_block_size: float | None = None,
) -> str:
    always_train_blocks = always_train_blocks or []
    always_train_mols = [m for b in always_train_blocks for m in b]
    always_train_cans = {m.smiles_canonical for m in always_train_mols}
    eligible_pool = [m for m in pool if m.smiles_canonical not in always_train_cans]
    eligible_cans = {m.smiles_canonical for m in eligible_pool}

    lines: list[str] = []
    lines.append("=" * 72)
    lines.append("VALIDATION REPORT — Scaffold-Split CV Folds")
    lines.append("=" * 72)
    lines.append(f"Dataset: {dataset}")
    lines.append(f"Output dir: {output_dir}")
    lines.append(f"Pool size: {len(pool)}")
    lines.append(f"N folds: {len(folds_tst)}")
    lines.append(f"Target test_size_per_fold: {test_size_per_fold}")
    lines.append(f"max_block_size_ratio: {max_block_size_ratio}")
    if max_allowed_block_size is not None:
        lines.append(
            f"Limiar de exclusão (size > limiar): {fmt(max_allowed_block_size, 2)}"
        )
    lines.append(f"Balance tolerance: ±{balance_tolerance_pp} pp")
    lines.append("")

    # --- Blocos excluídos da rotação de teste ---
    lines.append("-" * 72)
    lines.append("BLOCOS EXCLUÍDOS DA ROTAÇÃO DE TESTE")
    lines.append("-" * 72)
    if not always_train_blocks:
        lines.append(
            "(nenhum — todos os blocos são elegíveis para TST sob o limiar atual)"
        )
    else:
        n_excl = sum(len(b) for b in always_train_blocks)
        lines.append(
            f"N blocos excluídos: {len(always_train_blocks)} "
            f"({n_excl} moléculas = {fmt(100.0 * n_excl / len(pool), 2)}% do pool)"
        )
        lines.append(
            "Esses scaffolds ficam SEMPRE no TRN de todos os folds "
            "(nunca no TST de nenhum)."
        )
        lines.append("")
        lines.append(
            f"{'Scaffold':<40} {'size':>6} {'% pool':>8}"
        )
        for block in sorted(always_train_blocks, key=len, reverse=True):
            scaf = block_scaffold_id(block)
            scaf_disp = scaf if len(scaf) <= 40 else scaf[:37] + "..."
            pct = 100.0 * len(block) / len(pool) if pool else 0.0
            lines.append(f"{scaf_disp:<40} {len(block):>6} {fmt(pct, 2):>7}%")
    lines.append("")

    # Cobertura / disjunção dos TSTs (sobre o pool elegível)
    all_can: list[str] = []
    for fold_mols in folds_tst:
        all_can.extend(m.smiles_canonical for m in fold_mols)
    if len(all_can) != len(set(all_can)):
        abort("TSTs dos folds NÃO são mutuamente exclusivos (SMILES repetido).")
    if set(all_can) & always_train_cans:
        abort(
            "Bug: moléculas 'sempre treino' apareceram em algum TST "
            f"({len(set(all_can) & always_train_cans)})."
        )
    if set(all_can) != eligible_cans:
        missing = eligible_cans - set(all_can)
        extra = set(all_can) - eligible_cans
        abort(
            f"União dos TSTs não cobre exatamente o pool elegível. "
            f"missing={len(missing)} extra={len(extra)}"
        )
    lines.append(
        "OK: TSTs mutuamente exclusivos; união = pool elegível; "
        "blocos excluídos nunca entram em TST."
    )
    lines.append(
        f"Pool elegível para TST: {len(eligible_pool)} | "
        f"sempre-treino: {len(always_train_mols)}"
    )
    tst_sizes = [len(f) for f in folds_tst]
    if tst_sizes:
        lines.append(
            f"Tamanhos TST por fold: {tst_sizes} "
            f"(min={min(tst_sizes)}, max={max(tst_sizes)}, "
            f"amplitude={max(tst_sizes) - min(tst_sizes)})"
        )
    lines.append("")

    summary_rows: list[dict[str, Any]] = []
    any_leak_fail = False
    any_balance_warn = False

    for i, tst_mols in enumerate(folds_tst, start=1):
        tst_cans = {m.smiles_canonical for m in tst_mols}
        # TRN = todo o pool exceto o TST deste fold (inclui sempre-treino)
        trn_mols = [m for m in pool if m.smiles_canonical not in tst_cans]
        if not always_train_cans.issubset({m.smiles_canonical for m in trn_mols}):
            abort(f"Fold {i}: blocos 'sempre treino' ausentes do TRN.")

        trn_rec = to_mol_records(trn_mols)
        tst_rec = to_mol_records(tst_mols)
        metrics = ssd.analyze_split(trn_rec, tst_rec)

        leak_pct = metrics["scaffold_leakage_pct"]
        leak_ok = leak_pct == 0.0 and metrics["n_scaffold_leaked"] == 0
        if not leak_ok:
            any_leak_fail = True

        orig = load_original_proportions(original_dir, dataset, i)
        balance_ok = True
        balance_notes: list[str] = []
        if orig is None:
            balance_notes.append(
                f"AVISO: fold original {i} não encontrado em {original_dir} "
                f"— comparação Low/High omitida."
            )
            any_balance_warn = True
            balance_ok = False
        else:
            for key, label in [
                ("trn_low_pct", "TRN Low%"),
                ("trn_high_pct", "TRN High%"),
                ("tst_low_pct", "TST Low%"),
                ("tst_high_pct", "TST High%"),
            ]:
                diff = abs(metrics[key] - orig[key])
                if diff > balance_tolerance_pp:
                    balance_ok = False
                    any_balance_warn = True
                    balance_notes.append(
                        f"AVISO: {label} difere do fold original em "
                        f"{fmt(diff)} pp (scaffold={fmt(metrics[key])} vs "
                        f"original={fmt(orig[key])}; tol=±{balance_tolerance_pp})."
                    )

        # Alvo efetivo ≈ elegível / n_folds (mais informativo que test_size bruto
        # quando há exclusões)
        effective_target = (
            int(round(len(eligible_pool) / len(folds_tst))) if folds_tst else test_size_per_fold
        )
        size_note = ""
        if abs(len(tst_mols) - effective_target) > 0:
            size_note = (
                f"  (TST={len(tst_mols)}; alvo_efetivo≈{effective_target} "
                f"= elegíveis/{len(folds_tst)}; "
                f"test_size_cli={test_size_per_fold})"
            )

        lines.append("-" * 72)
        lines.append(f"FOLD {i}")
        lines.append("-" * 72)
        lines.append(f"N TRN / TST: {len(trn_mols)} / {len(tst_mols)}{size_note}")
        lines.append(
            f"(a) Scaffold leakage: {fmt(leak_pct)}%  "
            f"[{'SUCESSO' if leak_ok else 'FALHA'}]"
        )
        lines.append(
            f"    scaffolds vazados: {metrics['n_scaffold_leaked']} / "
            f"únicos={metrics['n_scaffold_unique']}"
        )
        lines.append(
            f"(b) Low/High vs original: "
            f"[{'SUCESSO' if balance_ok and orig is not None else 'AVISO'}]"
        )
        lines.append(
            f"    Scaffold-Split TRN Low/High%: "
            f"{fmt(metrics['trn_low_pct'])} / {fmt(metrics['trn_high_pct'])}"
        )
        lines.append(
            f"    Scaffold-Split TST Low/High%: "
            f"{fmt(metrics['tst_low_pct'])} / {fmt(metrics['tst_high_pct'])}"
        )
        if orig is not None:
            lines.append(
                f"    Original TRN Low/High%: "
                f"{fmt(orig['trn_low_pct'])} / {fmt(orig['trn_high_pct'])}"
            )
            lines.append(
                f"    Original TST Low/High%: "
                f"{fmt(orig['tst_low_pct'])} / {fmt(orig['tst_high_pct'])}"
            )
        for note in balance_notes:
            lines.append(f"    {note}")

        lines.append("(c) Tamanhos:")
        lines.append(
            f"    TRN={len(trn_mols)}  TST={len(tst_mols)}  "
            f"(pool - TST = TRN? {len(trn_mols) == len(pool) - len(tst_mols)})"
        )
        lines.append(
            f"    sempre-treino no TRN: {len(always_train_cans & {m.smiles_canonical for m in trn_mols})}"
            f"/{len(always_train_cans)}"
        )
        lines.append("(d) Distribuições:")
        lines.append(
            f"    LogP TRN: {ssd.fmt(metrics['trn_logp_mean'])} ± "
            f"{ssd.fmt(metrics['trn_logp_std'])}"
        )
        lines.append(
            f"    LogP TST: {ssd.fmt(metrics['tst_logp_mean'])} ± "
            f"{ssd.fmt(metrics['tst_logp_std'])}"
        )
        lines.append(
            f"    Heavy TRN: {ssd.fmt(metrics['trn_heavy_mean'])} ± "
            f"{ssd.fmt(metrics['trn_heavy_std'])}"
        )
        lines.append(
            f"    Heavy TST: {ssd.fmt(metrics['tst_heavy_mean'])} ± "
            f"{ssd.fmt(metrics['tst_heavy_std'])}"
        )
        lines.append("")

        summary_rows.append(
            {
                "fold": i,
                "leak_ok": leak_ok,
                "balance_ok": balance_ok and orig is not None,
                "n_trn": len(trn_mols),
                "n_tst": len(tst_mols),
                "leak_pct": leak_pct,
            }
        )

        if not leak_ok:
            abort(
                f"Fold {i}: leakage de scaffold = {leak_pct}% (deve ser 0%). "
                f"Bug na lógica de blocos — nenhum CSV foi escrito."
            )

        folds_tst[i - 1] = tst_mols

    lines.append("=" * 72)
    lines.append("RESUMO CONSOLIDADO")
    lines.append("=" * 72)
    lines.append(
        f"{'Fold':<6} {'(a) Leakage':<14} {'(b) Low/High':<14} "
        f"{'N_TRN':>7} {'N_TST':>7}"
    )
    for row in summary_rows:
        a = "SUCESSO" if row["leak_ok"] else "FALHA"
        b = "SUCESSO" if row["balance_ok"] else "AVISO"
        lines.append(
            f"{row['fold']:<6} {a:<14} {b:<14} {row['n_trn']:>7} {row['n_tst']:>7}"
        )
    if summary_rows:
        tst_list = [r["n_tst"] for r in summary_rows]
        lines.append(
            f"Amplitude dos TSTs: max-min = {max(tst_list) - min(tst_list)} "
            f"(min={min(tst_list)}, max={max(tst_list)})"
        )
    lines.append("")
    if any_leak_fail:
        lines.append("RESULTADO GLOBAL: FALHA (leakage ≠ 0 em algum fold).")
    elif any_balance_warn:
        lines.append(
            "RESULTADO GLOBAL: SUCESSO com AVISOS de balanceamento Low/High "
            "(leakage=0 em todos os folds; revisar avisos ±tolerância)."
        )
    else:
        lines.append(
            "RESULTADO GLOBAL: SUCESSO (leakage=0 e Low/High dentro da tolerância "
            "em todos os folds)."
        )
    lines.append("=" * 72)
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)

    if args.n_folds < 2:
        abort("--n_folds deve ser >= 2.")

    # 0) Fail-safe do diretório de saída (ANTES de qualquer escrita)
    assert_output_dir_safe(args.output_dir)

    expected_pool = (
        args.expected_pool_size
        if args.expected_pool_size is not None
        else EXPECTED_POOL_SIZE[args.dataset]
    )
    original_dir = args.original_folds_dir or os.path.dirname(
        os.path.abspath(args.pool_trn_csv)
    )

    print(f"Dataset: {args.dataset}")
    print(f"Pool TRN: {args.pool_trn_csv}")
    print(f"Pool TST: {args.pool_tst_csv}")
    print(f"Original folds dir (comparação): {original_dir}")
    print(f"Schema será inspecionado a partir dos CSVs de referência...")

    # 1) Reconstitui pool
    pool, fieldnames = load_pool_rows(
        args.pool_trn_csv, args.pool_tst_csv, args.dataset
    )
    print(f"Schema das colunas: {fieldnames}")
    print(f"Pool deduplicado: {len(pool)} (esperado: {expected_pool})")
    if len(pool) != expected_pool:
        abort(
            f"Tamanho do pool ({len(pool)}) ≠ esperado ({expected_pool}). "
            f"Pool incompleto ou duplicatas inesperadas — verifique os CSVs de referência."
        )

    # Contagem de linhas do TST de referência → default de test_size
    with open(args.pool_tst_csv, "r", encoding="utf-8", newline="") as f:
        n_tst_ref = sum(1 for _ in csv.DictReader(f))
    test_size = (
        args.test_size_per_fold
        if args.test_size_per_fold is not None
        else n_tst_ref
    )
    print(f"test_size_per_fold: {test_size} (referência TST: {n_tst_ref})")
    print(f"max_block_size_ratio: {args.max_block_size_ratio}")

    # 2–4) Blocos (por scaffold; Low∩High naturalmente no mesmo bloco)
    blocks = build_indivisible_blocks(pool)
    n_shared = sum(
        1
        for b in blocks
        if any(m.group == "low" for m in b) and any(m.group == "high" for m in b)
    )
    n_with_other = sum(1 for b in blocks if any(m.group == "other" for m in b))
    max_block = max(len(b) for b in blocks) if blocks else 0
    print(f"Blocos indivisíveis (por scaffold): {len(blocks)}")
    print(f"  shared Low∩High: {n_shared} | blocos com 'other': {n_with_other}")
    print(f"Maior bloco: {max_block} moléculas")

    # Pré-processamento: excluir blocos grandes da rotação de teste
    eligible_blocks, always_train_blocks, max_allowed = partition_blocks_by_max_size(
        blocks, test_size, args.max_block_size_ratio
    )
    n_always = sum(len(b) for b in always_train_blocks)
    n_eligible = sum(len(b) for b in eligible_blocks)
    print(
        f"Limiar exclusão: size > {fmt(max_allowed, 2)} "
        f"(= {test_size} × {args.max_block_size_ratio})"
    )
    print(
        f"Blocos sempre-treino: {len(always_train_blocks)} "
        f"({n_always} mols, {fmt(100.0 * n_always / len(pool), 2)}% do pool)"
    )
    for b in always_train_blocks:
        print(f"  EXCLUÍDO: scaffold={block_scaffold_id(b)!r} size={len(b)}")
    print(f"Blocos elegíveis para TST: {len(eligible_blocks)} ({n_eligible} mols)")

    if not eligible_blocks:
        abort(
            "Nenhum bloco elegível para TST após exclusão por max_block_size_ratio. "
            "Aumente o limiar ou reduza --max_block_size_ratio."
        )

    # Alvo de bin-packing: preferir o tamanho médio do pool elegível
    # (mantém test_size_per_fold como teto via score, mas evita perseguir 200
    # quando só há ~n_eligible/n_folds disponíveis).
    packing_target = min(
        test_size, max(1, int(round(n_eligible / args.n_folds)))
    )
    print(f"Alvo de packing por fold (efetivo): {packing_target}")

    # 5) Bin-packing só sobre blocos elegíveis
    folds_tst = assign_blocks_to_folds(
        eligible_blocks, args.n_folds, packing_target
    )
    for i, fold_mols in enumerate(folds_tst, start=1):
        n_low = sum(1 for m in fold_mols if m.group == "low")
        n_high = sum(1 for m in fold_mols if m.group == "high")
        n_other = sum(1 for m in fold_mols if m.group == "other")
        print(
            f"  Fold {i} TST preliminar: n={len(fold_mols)} "
            f"(Low={n_low}, High={n_high}, other={n_other})"
        )

    # 6) Validação (abort se leakage ≠ 0) — ainda sem escrever CSVs de fold
    report = validate_and_report(
        dataset=args.dataset,
        folds_tst=folds_tst,
        pool=pool,
        fieldnames=fieldnames,
        output_dir=os.path.abspath(args.output_dir),
        original_dir=original_dir,
        test_size_per_fold=test_size,
        balance_tolerance_pp=args.balance_tolerance_pp,
        always_train_blocks=always_train_blocks,
        max_block_size_ratio=args.max_block_size_ratio,
        max_allowed_block_size=max_allowed,
    )
    print(report)

    # Só agora cria o diretório e escreve (após validação OK de leakage)
    os.makedirs(args.output_dir, exist_ok=True)
    # Re-checa fail-safe (corrida com outro processo)
    existing = [n for n in os.listdir(args.output_dir) if not n.startswith(".")]
    if existing:
        abort(
            f"Diretório de saída deixou de estar vazio antes da escrita: "
            f"{args.output_dir} → {existing[:5]}"
        )

    prefix = FILE_PREFIX[args.dataset]
    for i, tst_mols in enumerate(folds_tst, start=1):
        tst_cans = {m.smiles_canonical for m in tst_mols}
        trn_mols = [m for m in pool if m.smiles_canonical not in tst_cans]
        trn_path = os.path.join(args.output_dir, f"{prefix}_TRN_fold{i}.csv")
        tst_path = os.path.join(args.output_dir, f"{prefix}_TST_fold{i}.csv")
        write_fold_csv(trn_path, trn_mols, fieldnames)
        write_fold_csv(tst_path, tst_mols, fieldnames)
        print(f"Escrito: {trn_path} ({len(trn_mols)})")
        print(f"Escrito: {tst_path} ({len(tst_mols)})")

    report_path = os.path.join(args.output_dir, "validation_report.txt")
    with open(report_path, "w", encoding="utf-8") as f:
        f.write(report)
    print(f"Relatório de validação: {report_path}")
    print("Concluído com segurança (folds originais intactos).")


if __name__ == "__main__":
    main()
