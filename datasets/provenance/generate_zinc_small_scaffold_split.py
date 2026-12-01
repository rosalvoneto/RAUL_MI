"""
Gera ZINC Small scaffold-split com pool ELEGÍVEL PARA TST ≈ 200
(após exclusão de blocos sobredimensionados), visando folds ~TRN/TST
proporcionais ao Dopamine (TST≈40), via subamostragem ITERATIVA.

Importa a lógica validada de Evaluation/generate_scaffold_split_folds.py
(sem reimplementar bin-packing / exclusão de blocos).

AUTORIZADO a sobrescrever dataset/CV-5-ScaffoldSplit-v2-Small/ e este script.
NÃO altera generate_scaffold_split_folds.py, CV-5-ScaffoldSplit-v2/, etc.

Uso:
  python Evaluation/generate_zinc_small_scaffold_split.py \\
    --output_dir dataset/CV-5-ScaffoldSplit-v2-Small \\
    --subsampling_seed 42 \\
    --allow_overwrite
"""

from __future__ import annotations

import argparse
import os
import random
import shutil
import statistics
import sys
from collections import Counter
from dataclasses import dataclass

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_EVAL_DIR = os.path.dirname(os.path.abspath(__file__))
for _p in (_REPO_ROOT, _EVAL_DIR):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import generate_scaffold_split_folds as gsf

FILE_PREFIX_SMALL = "Zinc_Small"
SUBSAMPLING_SEED_DEFAULT = 42
BLOCK_TRIM_SEED_DEFAULT = 42  # distinta semanticamente de subsampling_seed
TARGET_ELIGIBLE_DEFAULT = 200
TARGET_TRN_SIZE_DEFAULT = 160
ALWAYS_TRAIN_SCAFFOLD_DEFAULT = "c1ccccc1"  # benzeno
ELIGIBLE_TOL_LO = 190
ELIGIBLE_TOL_HI = 210
INITIAL_N_TOTAL_DEFAULT = 290  # 200 / (1 - 0.30) da tentativa anterior
MAX_ITERS_DEFAULT = 25


@dataclass
class SubsampleAttempt:
    iteration: int
    n_total: int
    n_low: int
    n_high: int
    n_always_train: int
    n_eligible: int
    n_excluded_blocks: int
    excluded_block_summary: str
    accepted: bool
    note: str = ""


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description=(
            "Subamostragem iterativa do ZINC curado até pool elegível≈200 "
            "após exclusão de blocos grandes; gera folds scaffold-split."
        )
    )
    p.add_argument(
        "--zinc_scaffold_dir",
        default=os.path.join(_REPO_ROOT, "dataset", "CV-5-ScaffoldSplit-v2"),
    )
    p.add_argument(
        "--dopamine_scaffold_dir",
        default=os.path.join(_REPO_ROOT, "dataset", "CV-5_Dopamine-ScaffoldSplit-v2"),
    )
    p.add_argument(
        "--output_dir",
        default=os.path.join(_REPO_ROOT, "dataset", "CV-5-ScaffoldSplit-v2-Small"),
    )
    p.add_argument("--subsampling_seed", type=int, default=SUBSAMPLING_SEED_DEFAULT)
    p.add_argument("--n_folds", type=int, default=5)
    p.add_argument(
        "--test_size_per_fold",
        type=int,
        default=None,
        help="Default: tamanho TST Dopamine fold1 (~40).",
    )
    p.add_argument("--max_block_size_ratio", type=float, default=1.0)
    p.add_argument(
        "--balance_tolerance_pp",
        type=float,
        default=gsf.BALANCE_TOLERANCE_PP_DEFAULT,
    )
    p.add_argument("--ref_fold", type=int, default=1)
    p.add_argument("--target_eligible", type=int, default=TARGET_ELIGIBLE_DEFAULT)
    p.add_argument("--eligible_tol_lo", type=int, default=ELIGIBLE_TOL_LO)
    p.add_argument("--eligible_tol_hi", type=int, default=ELIGIBLE_TOL_HI)
    p.add_argument("--initial_n_total", type=int, default=INITIAL_N_TOTAL_DEFAULT)
    p.add_argument("--max_iters", type=int, default=MAX_ITERS_DEFAULT)
    p.add_argument(
        "--allow_overwrite",
        action="store_true",
        help="Permite substituir dataset/CV-5-ScaffoldSplit-v2-Small/ se já existir.",
    )
    p.add_argument(
        "--block_trim_seed",
        type=int,
        default=BLOCK_TRIM_SEED_DEFAULT,
        help=(
            "Seed FIXA só para reduzir o bloco sempre-treino (benzeno) no TRN "
            "até ~target_trn_size. Não é subsampling_seed nem seed de treino."
        ),
    )
    p.add_argument(
        "--target_trn_size",
        type=int,
        default=TARGET_TRN_SIZE_DEFAULT,
        help="Alvo de moléculas no TRN após trim do bloco benzeno (default: 160).",
    )
    p.add_argument(
        "--always_train_scaffold",
        default=ALWAYS_TRAIN_SCAFFOLD_DEFAULT,
        help="Scaffold Murcko do bloco sempre-treino a trimar (default: benzeno).",
    )
    return p.parse_args(argv)


@dataclass
class FoldTrimResult:
    fold: int
    n_tst: int
    n_trn_before: int
    n_regular: int
    n_benzene_before: int
    n_benzene_kept: int
    n_trn_after: int
    leak_ok: bool
    leak_pct: float
    n_scaffold_leaked: int
    balance_ok: bool
    trn_low_pct_before: float
    trn_high_pct_before: float
    trn_low_pct_after: float
    trn_high_pct_after: float
    logp_mean_before: float
    logp_std_before: float
    logp_mean_after: float
    logp_std_after: float
    heavy_mean_before: float
    heavy_std_before: float
    heavy_mean_after: float
    heavy_std_after: float
    balance_notes: list[str]


def _mean_std(vals: list[float]) -> tuple[float, float]:
    if not vals:
        return float("nan"), float("nan")
    if len(vals) == 1:
        return float(vals[0]), 0.0
    return float(statistics.mean(vals)), float(statistics.stdev(vals))


def _group_counts(pool: list[gsf.PoolMol]) -> Counter:
    return Counter(m.group for m in pool)


def _even_positive(n: int) -> int:
    n = max(2, int(n))
    if n % 2:
        n += 1
    return n


def stratified_subsample_50_50(
    pool: list[gsf.PoolMol],
    target_n: int,
    subsampling_seed: int,
) -> list[gsf.PoolMol]:
    if target_n < 2 or target_n % 2 != 0:
        gsf.abort(f"target_n deve ser par e >=2 (recebido: {target_n}).")
    lows = [m for m in pool if m.group == "low"]
    highs = [m for m in pool if m.group == "high"]
    n_each = target_n // 2
    if len(lows) < n_each or len(highs) < n_each:
        gsf.abort(
            f"Pool insuficiente para 50/50 com n={target_n}: "
            f"Low={len(lows)} High={len(highs)} (precisa ≥{n_each} cada)."
        )
    rng = random.Random(int(subsampling_seed))
    lows_sorted = sorted(lows, key=lambda m: m.smiles_canonical)
    highs_sorted = sorted(highs, key=lambda m: m.smiles_canonical)
    out = rng.sample(lows_sorted, n_each) + rng.sample(highs_sorted, n_each)
    out.sort(key=lambda m: m.smiles_canonical)
    return out


def evaluate_subsample(
    pool_full: list[gsf.PoolMol],
    n_total: int,
    subsampling_seed: int,
    test_size_per_fold: int,
    max_block_size_ratio: float,
    iteration: int,
) -> tuple[list[gsf.PoolMol], list[list[gsf.PoolMol]], list[list[gsf.PoolMol]], float, SubsampleAttempt]:
    pool_small = stratified_subsample_50_50(pool_full, n_total, subsampling_seed)
    blocks = gsf.build_indivisible_blocks(pool_small)
    eligible_blocks, always_train_blocks, max_allowed = gsf.partition_blocks_by_max_size(
        blocks, test_size_per_fold, max_block_size_ratio
    )
    n_elig = sum(len(b) for b in eligible_blocks)
    n_always = sum(len(b) for b in always_train_blocks)
    counts = _group_counts(pool_small)
    excl_parts = [
        f"{gsf.block_scaffold_id(b)}:{len(b)}"
        for b in sorted(always_train_blocks, key=len, reverse=True)
    ]
    attempt = SubsampleAttempt(
        iteration=iteration,
        n_total=n_total,
        n_low=counts.get("low", 0),
        n_high=counts.get("high", 0),
        n_always_train=n_always,
        n_eligible=n_elig,
        n_excluded_blocks=len(always_train_blocks),
        excluded_block_summary="; ".join(excl_parts) if excl_parts else "(nenhum)",
        accepted=False,
    )
    return pool_small, eligible_blocks, always_train_blocks, max_allowed, attempt


def iterative_subsample(
    pool_full: list[gsf.PoolMol],
    *,
    subsampling_seed: int,
    test_size_per_fold: int,
    max_block_size_ratio: float,
    target_eligible: int,
    tol_lo: int,
    tol_hi: int,
    initial_n_total: int,
    max_iters: int,
) -> tuple[
    list[gsf.PoolMol],
    list[list[gsf.PoolMol]],
    list[list[gsf.PoolMol]],
    float,
    list[SubsampleAttempt],
]:
    n_total = _even_positive(initial_n_total)
    max_possible = 2 * min(
        sum(1 for m in pool_full if m.group == "low"),
        sum(1 for m in pool_full if m.group == "high"),
    )
    history: list[SubsampleAttempt] = []
    seen_n: set[int] = set()

    for it in range(1, max_iters + 1):
        n_total = min(n_total, max_possible)
        n_total = _even_positive(n_total)
        if n_total in seen_n and it > 1:
            # Evita loop: oscilação — escolhe o histórico mais perto do alvo
            best = min(history, key=lambda a: abs(a.n_eligible - target_eligible))
            best.note = (
                f"parada por oscilação de N_total; "
                f"reabrindo melhor tentativa it={best.iteration} "
                f"(elegível={best.n_eligible})"
            )
            pool_small, elig, always, max_allowed, attempt = evaluate_subsample(
                pool_full,
                best.n_total,
                subsampling_seed,
                test_size_per_fold,
                max_block_size_ratio,
                iteration=it,
            )
            attempt.accepted = tol_lo <= attempt.n_eligible <= tol_hi
            attempt.note = best.note
            history.append(attempt)
            if attempt.accepted:
                return pool_small, elig, always, max_allowed, history
            gsf.abort(
                "Iteração oscilou sem atingir faixa elegível "
                f"[{tol_lo},{tol_hi}]. Histórico: "
                + ", ".join(f"N={a.n_total}->elig={a.n_eligible}" for a in history)
            )

        seen_n.add(n_total)
        pool_small, elig, always, max_allowed, attempt = evaluate_subsample(
            pool_full,
            n_total,
            subsampling_seed,
            test_size_per_fold,
            max_block_size_ratio,
            iteration=it,
        )

        if tol_lo <= attempt.n_eligible <= tol_hi:
            attempt.accepted = True
            attempt.note = "convergido (elegível na faixa alvo)"
            history.append(attempt)
            return pool_small, elig, always, max_allowed, history

        # Ajuste proporcional: N_new ≈ N_old * target / elegível
        if attempt.n_eligible <= 0:
            attempt.note = "elegível=0; aumentando N_total agressivamente"
            history.append(attempt)
            n_total = _even_positive(min(max_possible, max(n_total + 40, int(n_total * 1.25))))
            continue

        scale = target_eligible / float(attempt.n_eligible)
        n_next = _even_positive(int(round(n_total * scale)))
        # Evita passo nulo
        if n_next == n_total:
            n_next = _even_positive(n_total + (2 if scale > 1 else -2))
        n_next = max(2, min(max_possible, n_next))
        attempt.note = (
            f"fora da faixa [{tol_lo},{tol_hi}]; "
            f"próximo N_total={n_next} (scale={gsf.fmt(scale, 4)})"
        )
        history.append(attempt)
        n_total = n_next

    gsf.abort(
        f"Não convergiu em {max_iters} iterações para elegível∈[{tol_lo},{tol_hi}]. "
        "Histórico: "
        + ", ".join(f"it{a.iteration}:N={a.n_total}->elig={a.n_eligible}" for a in history)
    )


def composition_block(title: str, pool: list[gsf.PoolMol]) -> list[str]:
    counts = _group_counts(pool)
    n = len(pool)
    lp_m, lp_s = _mean_std([m.logp for m in pool])
    hv_m, hv_s = _mean_std([float(m.heavy_atoms) for m in pool])
    return [
        title,
        f"  N={n}",
        f"  Low/High/other: {counts.get('low', 0)} / {counts.get('high', 0)} / "
        f"{counts.get('other', 0)}",
        f"  Low%: {gsf.fmt(100.0 * counts.get('low', 0) / n if n else 0)}  "
        f"High%: {gsf.fmt(100.0 * counts.get('high', 0) / n if n else 0)}",
        f"  LogP: {gsf.fmt(lp_m, 4)} ± {gsf.fmt(lp_s, 4)}",
        f"  Heavy-atom-count: {gsf.fmt(hv_m, 4)} ± {gsf.fmt(hv_s, 4)}",
    ]


def build_iteration_history_section(history: list[SubsampleAttempt]) -> str:
    lines = [
        "=" * 72,
        "HISTÓRICO DE ITERAÇÕES DE SUBAMOSTRAGEM",
        "=" * 72,
        "Alvo: pool elegível para TST ≈ 200 (faixa configurável), "
        "após exclusão de blocos size > test_size×max_block_size_ratio.",
        "",
        f"{'it':>3} {'N_total':>8} {'Low':>5} {'High':>5} "
        f"{'always':>7} {'elig':>6} {'n_excl':>6} {'ok':>3}  exclusões / nota",
    ]
    for a in history:
        ok = "Y" if a.accepted else "N"
        lines.append(
            f"{a.iteration:>3} {a.n_total:>8} {a.n_low:>5} {a.n_high:>5} "
            f"{a.n_always_train:>7} {a.n_eligible:>6} {a.n_excluded_blocks:>6} "
            f"{ok:>3}  {a.excluded_block_summary}"
        )
        if a.note:
            lines.append(f"     → {a.note}")
    lines.append("")
    accepted = [a for a in history if a.accepted]
    if accepted:
        a = accepted[-1]
        lines.append(
            f"CONVERGÊNCIA: it={a.iteration}, N_total={a.n_total}, "
            f"elegível={a.n_eligible}, sempre-treino={a.n_always_train}."
        )
    lines.append("=" * 72)
    lines.append("")
    return "\n".join(lines) + "\n"


def build_subsampling_report_section(
    pool_full: list[gsf.PoolMol],
    pool_small: list[gsf.PoolMol],
    dopamine_pool_n: int,
    subsampling_seed: int,
    zinc_source_dir: str,
    target_eligible: int,
    history: list[SubsampleAttempt],
) -> str:
    lines: list[str] = []
    lines.append("=" * 72)
    lines.append("SUBAMOSTRAGEM ESTRATIFICADA ITERATIVA (elegível≈200 pós-exclusão)")
    lines.append("=" * 72)
    lines.append(f"Fonte do pool curado: {os.path.abspath(zinc_source_dir)}")
    lines.append(f"Tamanho do pool Dopamine (referência): {dopamine_pool_n}")
    lines.append(f"subsampling_seed (NÃO é seed de treino): {subsampling_seed}")
    lines.append(f"target_eligible (pós-exclusão de blocos grandes): {target_eligible}")
    lines.append("Estratégia por iteração: 50% Low + 50% High; depois aplica limiar de bloco.")
    lines.append("")
    lines.extend(composition_block("ANTES (pool ZINC curado ~1000):", pool_full))
    lines.append("")
    lines.extend(composition_block("DEPOIS (pool ZINC Small aceito):", pool_small))
    lines.append("")
    c0, c1 = _group_counts(pool_full), _group_counts(pool_small)
    n0, n1 = len(pool_full), len(pool_small)
    lp0, lp1 = _mean_std([m.logp for m in pool_full]), _mean_std([m.logp for m in pool_small])
    hv0 = _mean_std([float(m.heavy_atoms) for m in pool_full])
    hv1 = _mean_std([float(m.heavy_atoms) for m in pool_small])
    lines.append("COMPARAÇÃO LADO A LADO")
    lines.append(f"  {'metric':<28} {'full':>14} {'small':>14}")
    lines.append(f"  {'N':<28} {n0:>14} {n1:>14}")
    lines.append(f"  {'Low count':<28} {c0.get('low', 0):>14} {c1.get('low', 0):>14}")
    lines.append(f"  {'High count':<28} {c0.get('high', 0):>14} {c1.get('high', 0):>14}")
    lines.append(
        f"  {'Low %':<28} {gsf.fmt(100.0 * c0.get('low', 0) / n0):>14} "
        f"{gsf.fmt(100.0 * c1.get('low', 0) / n1):>14}"
    )
    lines.append(
        f"  {'High %':<28} {gsf.fmt(100.0 * c0.get('high', 0) / n0):>14} "
        f"{gsf.fmt(100.0 * c1.get('high', 0) / n1):>14}"
    )
    lines.append(f"  {'LogP mean':<28} {gsf.fmt(lp0[0], 4):>14} {gsf.fmt(lp1[0], 4):>14}")
    lines.append(f"  {'LogP std':<28} {gsf.fmt(lp0[1], 4):>14} {gsf.fmt(lp1[1], 4):>14}")
    lines.append(f"  {'Heavy mean':<28} {gsf.fmt(hv0[0], 4):>14} {gsf.fmt(hv1[0], 4):>14}")
    lines.append(f"  {'Heavy std':<28} {gsf.fmt(hv0[1], 4):>14} {gsf.fmt(hv1[1], 4):>14}")
    lines.append("")
    if c1.get("low", 0) != c1.get("high", 0):
        gsf.abort(f"Low/High não 50/50 no pool aceito: {dict(c1)}")
    lines.append(
        f"OK: Low/High = 50/50 no pool total amostrado "
        f"(Low={c1['low']}, High={c1['high']})."
    )
    lines.append("=" * 72)
    lines.append("")
    lines.append(build_iteration_history_section(history))
    return "\n".join(lines)


def trim_benzene_from_trn(
    trn_mols: list[gsf.PoolMol],
    *,
    target_trn: int,
    rng: random.Random,
    always_scaffold: str,
) -> tuple[list[gsf.PoolMol], int, int, int]:
    """
    Remove moléculas ALEATORIAMENTE só do bloco always_scaffold (benzeno).
    A parte 'regular' (demais scaffolds) permanece intacta.
    Retorna (trn_trimmed, n_regular, n_benzene_before, n_benzene_kept).
    """
    regular = [m for m in trn_mols if m.scaffold != always_scaffold]
    benzene = [m for m in trn_mols if m.scaffold == always_scaffold]
    n_keep = max(0, int(target_trn) - len(regular))
    n_keep = min(n_keep, len(benzene))
    if n_keep >= len(benzene):
        kept = list(benzene)
    else:
        kept = rng.sample(benzene, n_keep)
        # ordem estável no CSV: ordem original relativa dentro do bloco
        kept_cans = {m.smiles_canonical for m in kept}
        kept = [m for m in benzene if m.smiles_canonical in kept_cans]
    return regular + kept, len(regular), len(benzene), len(kept)


def _pool_logp_heavy(
    mols: list[gsf.PoolMol],
) -> tuple[float, float, float, float]:
    logps = [m.logp for m in mols]
    heavies = [float(m.heavy_atoms) for m in mols]
    lm, ls = _mean_std(logps)
    hm, hs = _mean_std(heavies)
    return lm, ls, hm, hs


def apply_block_trim_and_validate(
    *,
    folds_tst: list[list[gsf.PoolMol]],
    pool_small: list[gsf.PoolMol],
    always_scaffold: str,
    target_trn: int,
    block_trim_seed: int,
    original_dir: str,
    balance_tolerance_pp: float,
) -> tuple[list[tuple[list[gsf.PoolMol], list[gsf.PoolMol]]], list[FoldTrimResult], str]:
    """
    Para cada fold: TRN = pool\\TST, depois trim só do benzeno até ~target_trn.
    TST permanece intacto. Valida leakage e Low/High no TRN final.
    """
    ssd = gsf.ssd
    rng = random.Random(block_trim_seed)
    written: list[tuple[list[gsf.PoolMol], list[gsf.PoolMol]]] = []
    results: list[FoldTrimResult] = []
    any_leak_fail = False
    any_balance_warn = False

    for i, tst_mols in enumerate(folds_tst, start=1):
        tst_cans = {m.smiles_canonical for m in tst_mols}
        trn_before = [m for m in pool_small if m.smiles_canonical not in tst_cans]
        trn_after, n_regular, n_benz_before, n_benz_kept = trim_benzene_from_trn(
            trn_before,
            target_trn=target_trn,
            rng=rng,
            always_scaffold=always_scaffold,
        )

        # Sanidade: TST intacto; regular intacta; só benzeno reduzido
        assert len(tst_mols) == len(folds_tst[i - 1])
        assert n_regular == sum(1 for m in trn_before if m.scaffold != always_scaffold)
        assert set(m.smiles_canonical for m in trn_after if m.scaffold != always_scaffold) == {
            m.smiles_canonical for m in trn_before if m.scaffold != always_scaffold
        }
        assert {m.smiles_canonical for m in trn_after} <= {
            m.smiles_canonical for m in trn_before
        }
        assert not ({m.smiles_canonical for m in trn_after} & tst_cans)

        metrics_before = ssd.analyze_split(
            gsf.to_mol_records(trn_before), gsf.to_mol_records(tst_mols)
        )
        metrics_after = ssd.analyze_split(
            gsf.to_mol_records(trn_after), gsf.to_mol_records(tst_mols)
        )
        leak_ok = (
            metrics_after["scaffold_leakage_pct"] == 0.0
            and metrics_after["n_scaffold_leaked"] == 0
        )
        if not leak_ok:
            any_leak_fail = True

        orig = gsf.load_original_proportions(original_dir, "zinc", i)
        balance_ok = True
        balance_notes: list[str] = []
        if orig is None:
            balance_ok = False
            any_balance_warn = True
            balance_notes.append(
                f"AVISO: fold original {i} não encontrado — Low/High omitido."
            )
        else:
            for key, label in [
                ("trn_low_pct", "TRN Low%"),
                ("trn_high_pct", "TRN High%"),
                ("tst_low_pct", "TST Low%"),
                ("tst_high_pct", "TST High%"),
            ]:
                diff = abs(metrics_after[key] - orig[key])
                if diff > balance_tolerance_pp:
                    balance_ok = False
                    any_balance_warn = True
                    balance_notes.append(
                        f"AVISO: {label} difere do original em "
                        f"{gsf.fmt(diff)} pp "
                        f"(após={gsf.fmt(metrics_after[key])} vs "
                        f"orig={gsf.fmt(orig[key])}; tol=±{balance_tolerance_pp})."
                    )

        lm_b, ls_b, hm_b, hs_b = _pool_logp_heavy(trn_before)
        lm_a, ls_a, hm_a, hs_a = _pool_logp_heavy(trn_after)

        results.append(
            FoldTrimResult(
                fold=i,
                n_tst=len(tst_mols),
                n_trn_before=len(trn_before),
                n_regular=n_regular,
                n_benzene_before=n_benz_before,
                n_benzene_kept=n_benz_kept,
                n_trn_after=len(trn_after),
                leak_ok=leak_ok,
                leak_pct=float(metrics_after["scaffold_leakage_pct"]),
                n_scaffold_leaked=int(metrics_after["n_scaffold_leaked"]),
                balance_ok=balance_ok and orig is not None,
                trn_low_pct_before=float(metrics_before["trn_low_pct"]),
                trn_high_pct_before=float(metrics_before["trn_high_pct"]),
                trn_low_pct_after=float(metrics_after["trn_low_pct"]),
                trn_high_pct_after=float(metrics_after["trn_high_pct"]),
                logp_mean_before=lm_b,
                logp_std_before=ls_b,
                logp_mean_after=lm_a,
                logp_std_after=ls_a,
                heavy_mean_before=hm_b,
                heavy_std_before=hs_b,
                heavy_mean_after=hm_a,
                heavy_std_after=hs_a,
                balance_notes=balance_notes,
            )
        )
        written.append((trn_after, tst_mols))

        if not leak_ok:
            gsf.abort(
                f"Fold {i} pós-trim: leakage={metrics_after['scaffold_leakage_pct']}% "
                "(deve ser 0). Nenhum CSV escrito."
            )

    section = build_block_trim_report_section(
        results=results,
        always_scaffold=always_scaffold,
        target_trn=target_trn,
        block_trim_seed=block_trim_seed,
        any_leak_fail=any_leak_fail,
        any_balance_warn=any_balance_warn,
        balance_tolerance_pp=balance_tolerance_pp,
    )
    return written, results, section


def build_block_trim_report_section(
    *,
    results: list[FoldTrimResult],
    always_scaffold: str,
    target_trn: int,
    block_trim_seed: int,
    any_leak_fail: bool,
    any_balance_warn: bool,
    balance_tolerance_pp: float,
) -> str:
    lines: list[str] = []
    lines.append("=" * 72)
    lines.append("REDUÇÃO DO BLOCO SEMPRE-TREINO PARA TRN≈160")
    lines.append("=" * 72)
    lines.append(
        "Objetivo: aproximar o TRN do tamanho Dopamine (~160) SEM alterar o TST."
    )
    lines.append(
        "Método: após o scaffold-split, o TRN de cada fold = (a) moléculas "
        "regulares (pool elegível − TST) + (b) bloco sempre-treino "
        f"(scaffold={always_scaffold!r}). Reduz-se APENAS (b), por "
        "subamostra aleatória com seed dedicada; (a) e o TST ficam intactos."
    )
    lines.append(f"block_trim_seed (NÃO é subsampling_seed nem seed de treino): {block_trim_seed}")
    lines.append(f"target_trn_size: {target_trn}")
    lines.append(
        f"n_keep_benzeno por fold = max(0, target_trn_size − n_regular); "
        f"tolerância Low/High pós-trim: ±{balance_tolerance_pp} pp vs Zinc_1000."
    )
    lines.append("")
    lines.append(
        f"{'Fold':>4} {'TST':>4} {'TRN_pre':>7} {'regular':>7} "
        f"{'benz_pre':>8} {'benz_keep':>9} {'TRN_pos':>7} "
        f"{'leak':>6} {'L/H':>8}"
    )
    for r in results:
        leak_s = "OK" if r.leak_ok else "FAIL"
        bal_s = "OK" if r.balance_ok else "AVISO"
        lines.append(
            f"{r.fold:>4} {r.n_tst:>4} {r.n_trn_before:>7} {r.n_regular:>7} "
            f"{r.n_benzene_before:>8} {r.n_benzene_kept:>9} {r.n_trn_after:>7} "
            f"{leak_s:>6} {bal_s:>8}"
        )
    lines.append("")
    lines.append("Detalhe por fold (composições e distribuições TRN antes→depois):")
    for r in results:
        lines.append(f"  Fold {r.fold}:")
        lines.append(
            f"    TRN={r.n_trn_after} = regular {r.n_regular} + "
            f"benzeno remanescente {r.n_benzene_kept} "
            f"(antes: TRN={r.n_trn_before}, benzeno={r.n_benzene_before}); "
            f"TST={r.n_tst} (intacto)"
        )
        lines.append(
            f"    Leakage pós-trim: {gsf.fmt(r.leak_pct)}% "
            f"(scaffolds vazados={r.n_scaffold_leaked}) "
            f"[{'SUCESSO' if r.leak_ok else 'FALHA'}]"
        )
        lines.append(
            f"    Low/High TRN antes: "
            f"{gsf.fmt(r.trn_low_pct_before)} / {gsf.fmt(r.trn_high_pct_before)}"
        )
        lines.append(
            f"    Low/High TRN depois: "
            f"{gsf.fmt(r.trn_low_pct_after)} / {gsf.fmt(r.trn_high_pct_after)} "
            f"[{'SUCESSO' if r.balance_ok else 'AVISO'}]"
        )
        for note in r.balance_notes:
            lines.append(f"    {note}")
        lines.append(
            f"    LogP TRN antes:  {gsf.fmt(r.logp_mean_before)} ± "
            f"{gsf.fmt(r.logp_std_before)}"
        )
        lines.append(
            f"    LogP TRN depois: {gsf.fmt(r.logp_mean_after)} ± "
            f"{gsf.fmt(r.logp_std_after)}"
        )
        lines.append(
            f"    Heavy TRN antes:  {gsf.fmt(r.heavy_mean_before)} ± "
            f"{gsf.fmt(r.heavy_std_before)}"
        )
        lines.append(
            f"    Heavy TRN depois: {gsf.fmt(r.heavy_mean_after)} ± "
            f"{gsf.fmt(r.heavy_std_after)}"
        )
    lines.append("")
    if any_leak_fail:
        lines.append("RESULTADO PÓS-TRIM: FALHA (leakage ≠ 0).")
    elif any_balance_warn:
        lines.append(
            "RESULTADO PÓS-TRIM: SUCESSO com AVISOS de balanceamento Low/High "
            "(leakage=0; TST intacto; revisar avisos ±tolerância)."
        )
    else:
        lines.append(
            "RESULTADO PÓS-TRIM: SUCESSO (leakage=0, Low/High dentro da "
            "tolerância, TST intacto, trim só no bloco benzeno)."
        )
    lines.append("=" * 72)
    return "\n".join(lines) + "\n"


def prepare_output_dir(output_dir: str, allow_overwrite: bool) -> None:
    path = os.path.abspath(output_dir)
    if os.path.exists(path):
        if not os.path.isdir(path):
            gsf.abort(f"--output_dir existe mas não é diretório: {path}")
        existing = [n for n in os.listdir(path) if not n.startswith(".")]
        if existing and not allow_overwrite:
            gsf.abort(
                f"--output_dir já contém {len(existing)} item(ns): {path}. "
                f"Passe --allow_overwrite para substituir (autorizado nesta tarefa)."
            )
        if existing and allow_overwrite:
            print(f"OVERWRITE: removendo conteúdo anterior de {path}")
            shutil.rmtree(path)
    print(f"OK: saída será criada em {path}")


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    if args.n_folds < 2:
        gsf.abort("--n_folds deve ser >= 2.")

    prepare_output_dir(args.output_dir, args.allow_overwrite)

    zinc_dir = os.path.abspath(args.zinc_scaffold_dir)
    dop_dir = os.path.abspath(args.dopamine_scaffold_dir)
    out_dir = os.path.abspath(args.output_dir)

    zinc_trn = os.path.join(zinc_dir, f"Zinc_1000_TRN_fold{args.ref_fold}.csv")
    zinc_tst = os.path.join(zinc_dir, f"Zinc_1000_TST_fold{args.ref_fold}.csv")
    dop_trn = os.path.join(dop_dir, "Dopamine_TRN_fold1.csv")
    dop_tst = os.path.join(dop_dir, "Dopamine_TST_fold1.csv")
    for path in (zinc_trn, zinc_tst, dop_trn, dop_tst):
        if not os.path.isfile(path):
            gsf.abort(f"Arquivo não encontrado: {path}")

    dop_pool, _ = gsf.load_pool_rows(dop_trn, dop_tst, "dopamine")
    dopamine_n = len(dop_pool)
    if dopamine_n != gsf.EXPECTED_POOL_SIZE["dopamine"]:
        gsf.abort(f"Pool Dopamine={dopamine_n} ≠ 200.")

    test_size = (
        args.test_size_per_fold
        if args.test_size_per_fold is not None
        else sum(1 for _ in open(dop_tst, encoding="utf-8")) - 1
    )
    print(f"File prefix: {FILE_PREFIX_SMALL}_*")
    print(f"subsampling_seed={args.subsampling_seed}")
    print(
        f"block_trim_seed={args.block_trim_seed} "
        f"| target_trn_size={args.target_trn_size} "
        f"| always_train_scaffold={args.always_train_scaffold!r}"
    )
    print(f"Dopamine pool={dopamine_n} | test_size_per_fold={test_size}")
    print(
        f"target_eligible={args.target_eligible} "
        f"faixa=[{args.eligible_tol_lo},{args.eligible_tol_hi}] "
        f"initial_n_total={args.initial_n_total}"
    )

    pool_full, fieldnames = gsf.load_pool_rows(zinc_trn, zinc_tst, "zinc")
    if len(pool_full) != gsf.EXPECTED_POOL_SIZE["zinc"]:
        gsf.abort(f"Pool ZINC={len(pool_full)} ≠ 1000.")
    print(f"Pool ZINC curado: {len(pool_full)} | schema={fieldnames}")

    # Blocos no pool completo (informação; a exclusão efetiva é na subamostra)
    blocks_full = gsf.build_indivisible_blocks(pool_full)
    elig_full, always_full, _ = gsf.partition_blocks_by_max_size(
        blocks_full, test_size, args.max_block_size_ratio
    )
    print(
        f"No pool completo (info): blocos={len(blocks_full)}, "
        f"sempre-treino={sum(len(b) for b in always_full)} "
        f"({[gsf.block_scaffold_id(b)+':'+str(len(b)) for b in always_full]}), "
        f"elegível={sum(len(b) for b in elig_full)}"
    )

    pool_small, eligible_blocks, always_train_blocks, max_allowed, history = (
        iterative_subsample(
            pool_full,
            subsampling_seed=args.subsampling_seed,
            test_size_per_fold=test_size,
            max_block_size_ratio=args.max_block_size_ratio,
            target_eligible=args.target_eligible,
            tol_lo=args.eligible_tol_lo,
            tol_hi=args.eligible_tol_hi,
            initial_n_total=args.initial_n_total,
            max_iters=args.max_iters,
        )
    )
    n_eligible = sum(len(b) for b in eligible_blocks)
    n_always = sum(len(b) for b in always_train_blocks)
    print(
        f"ACEITO: N_total={len(pool_small)} | elegível={n_eligible} | "
        f"sempre-treino={n_always} | limiar size>{gsf.fmt(max_allowed, 2)}"
    )
    for b in always_train_blocks:
        print(f"  EXCLUÍDO: scaffold={gsf.block_scaffold_id(b)!r} size={len(b)}")

    subsample_section = build_subsampling_report_section(
        pool_full=pool_full,
        pool_small=pool_small,
        dopamine_pool_n=dopamine_n,
        subsampling_seed=args.subsampling_seed,
        zinc_source_dir=zinc_dir,
        target_eligible=args.target_eligible,
        history=history,
    )
    print(subsample_section)

    packing_target = min(
        test_size, max(1, int(round(n_eligible / args.n_folds)))
    )
    print(f"Alvo de packing por fold (efetivo): {packing_target}")
    folds_tst = gsf.assign_blocks_to_folds(
        eligible_blocks, args.n_folds, packing_target
    )
    for i, fold_mols in enumerate(folds_tst, start=1):
        n_low = sum(1 for m in fold_mols if m.group == "low")
        n_high = sum(1 for m in fold_mols if m.group == "high")
        print(f"  Fold {i} TST preliminar: n={len(fold_mols)} (Low={n_low}, High={n_high})")

    header = (
        "=" * 72 + "\n"
        "VALIDATION REPORT — ZINC Small Scaffold-Split (elegível≈200 pós-exclusão)\n"
        + "=" * 72 + "\n"
        f"File prefix: {FILE_PREFIX_SMALL}_TRN/TST_fold{{k}}.csv\n"
        f"Output dir: {out_dir}\n"
        f"subsampling_seed: {args.subsampling_seed}\n"
        f"block_trim_seed: {args.block_trim_seed} "
        f"(reduz bloco sempre-treino no TRN; ≠ seed de treino)\n"
        f"target_eligible: {args.target_eligible} "
        f"(faixa [{args.eligible_tol_lo},{args.eligible_tol_hi}])\n"
        f"target_trn_size (após trim do benzeno): {args.target_trn_size}\n"
        "NOTE: Low/High checado vs Zinc_1000 scaffold folds "
        f"(±{args.balance_tolerance_pp} pp). "
        "Seção de folds abaixo = pré-trim (TRN com bloco benzeno completo); "
        "CSVs finais e seção REDUÇÃO DO BLOCO refletem TRN≈160.\n\n"
    )

    # Pré-trim: valida packing/leakage com bloco sempre-treino completo
    report_core = gsf.validate_and_report(
        dataset="zinc",
        folds_tst=folds_tst,
        pool=pool_small,
        fieldnames=fieldnames,
        output_dir=out_dir,
        original_dir=zinc_dir,
        test_size_per_fold=test_size,
        balance_tolerance_pp=args.balance_tolerance_pp,
        always_train_blocks=always_train_blocks,
        max_block_size_ratio=args.max_block_size_ratio,
        max_allowed_block_size=max_allowed,
    )

    fold_pairs, trim_results, trim_section = apply_block_trim_and_validate(
        folds_tst=folds_tst,
        pool_small=pool_small,
        always_scaffold=args.always_train_scaffold,
        target_trn=args.target_trn_size,
        block_trim_seed=args.block_trim_seed,
        original_dir=zinc_dir,
        balance_tolerance_pp=args.balance_tolerance_pp,
    )
    print(trim_section)

    full_report = header + subsample_section + report_core + "\n" + trim_section
    print(full_report)

    os.makedirs(out_dir, exist_ok=True)
    existing = [n for n in os.listdir(out_dir) if not n.startswith(".")]
    if existing:
        gsf.abort(f"Saída não vazia antes da escrita: {existing[:5]}")

    for i, (trn_mols, tst_mols) in enumerate(fold_pairs, start=1):
        trn_path = os.path.join(out_dir, f"{FILE_PREFIX_SMALL}_TRN_fold{i}.csv")
        tst_path = os.path.join(out_dir, f"{FILE_PREFIX_SMALL}_TST_fold{i}.csv")
        gsf.write_fold_csv(trn_path, trn_mols, fieldnames)
        gsf.write_fold_csv(tst_path, tst_mols, fieldnames)
        tr = trim_results[i - 1]
        print(
            f"Escrito: {trn_path} (TRN={len(trn_mols)} = "
            f"regular {tr.n_regular} + benz {tr.n_benzene_kept})"
        )
        print(f"Escrito: {tst_path} (TST={len(tst_mols)})")

    report_path = os.path.join(out_dir, "validation_report.txt")
    with open(report_path, "w", encoding="utf-8") as f:
        f.write(full_report)
    print(f"Relatório: {report_path}")
    print("Concluído.")


if __name__ == "__main__":
    main()
