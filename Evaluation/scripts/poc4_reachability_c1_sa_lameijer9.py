"""
poc4_reachability_c1_sa_lameijer9.py — Alcançabilidade Greedy vs Beam (Lameijer-9)
no critério C1 "endurecido" com SA:

  sucesso <=> LogP∈[2,3] ∧ QED≥0.75 ∧ Tan≥0.70 ∧ SA≤4.0

Mesmos datasets/protocolo do poc2 C1 (Zinc / Dopamine ScaffoldSplit fold1).
Espaço de ação: reusa poc2_action_space_lameijer9 + poc2_action_validator.
SA Score: Evaluation/poc4_sa_score.py (RDKit Contrib).

Utilidade (guia; Greedy e Beam idênticos):
  U = f_LogP * f_QED * f_Tanimoto * f_SA   (product; termos saturados)

REGRA ABSOLUTA — isolamento:
  - CUDA_VISIBLE_DEVICES="" ; CPU/RDKit only
  - Apenas arquivos novos com prefixo poc4_ (+ imports read-only de poc2_*)
  - Não altera fluxo principal / config.yaml / batch_runs_*
"""

from __future__ import annotations

import os

os.environ["CUDA_VISIBLE_DEVICES"] = ""

import argparse
import csv
import inspect
import json
import statistics
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from Evaluation.greedy_baseline import canonical_smiles
from Evaluation.poc_reachability_test_qed_logp import (
    DEFAULT_HORIZON,
    DEFAULT_LOGP_MAX,
    DEFAULT_LOGP_MIN,
    check_isolation,
    mol_logp_qed,
)
from Evaluation.poc_reachability_test_qed_logp_tanimoto import tanimoto_to_lead
from Evaluation.poc2_action_space_lameijer9 import enumerate_valid_successors
from Evaluation.poc2_action_validator import Poc2ActionValidator
from poc4_sa_score import calculate_sa
from Services.load_files_smiles import get_morgan_fingerprint, getSmilesFromFile

# Defaults = C1 endurecido (fixados a priori)
DEFAULT_QED_THRESHOLD = 0.75
DEFAULT_TANIMOTO_THRESHOLD = 0.70
DEFAULT_SA_MAX = 4.0
DEFAULT_M_LOGP = 1.0
DEFAULT_M_SA = 2.0  # decaimento linear fora da banda SA≤4


def f_logp(x: float | None, logp_min: float, logp_max: float, m_logp: float) -> float:
    if x is None:
        return 0.0
    if logp_min <= x <= logp_max:
        return 1.0
    dist = min(abs(x - logp_min), abs(x - logp_max))
    if m_logp <= 0:
        return 0.0
    return max(0.0, 1.0 - dist / m_logp)


def f_sat(x: float | None, threshold: float) -> float:
    if x is None or threshold <= 0:
        return 0.0
    return min(x / threshold, 1.0)


def f_sa(sa: float | None, sa_max: float, m_sa: float) -> float:
    """SA menor é melhor: 1.0 se sa≤sa_max; decai linearmente acima."""
    if sa is None:
        return 0.0
    if sa <= sa_max:
        return 1.0
    if m_sa <= 0:
        return 0.0
    return max(0.0, 1.0 - (sa - sa_max) / m_sa)


def poc4_joint_utility(
    logp, qed, tanimoto, sa, *,
    logp_min, logp_max, m_logp, qed_threshold, tanimoto_threshold, sa_max, m_sa,
    utility_form: str,
) -> float:
    fl = f_logp(logp, logp_min, logp_max, m_logp)
    fq = f_sat(qed, qed_threshold)
    ft = f_sat(tanimoto, tanimoto_threshold)
    fs = f_sa(sa, sa_max, m_sa)
    if utility_form == "weighted":
        return float((fl + fq + ft + fs) / 4.0)
    return float(fl * fq * ft * fs)


def binary_success_c1_sa(
    logp, qed, tanimoto, sa, *,
    logp_min, logp_max, qed_threshold, tanimoto_threshold, sa_max,
) -> bool:
    if logp is None or qed is None or tanimoto is None or sa is None:
        return False
    return (
        (logp_min <= logp <= logp_max)
        and (qed >= qed_threshold)
        and (tanimoto >= tanimoto_threshold)
        and (sa <= sa_max)
    )


@dataclass
class SearchResult:
    method: str
    smiles_original: str
    initial_logp: float | None
    initial_qed: float | None
    initial_tanimoto: float | None
    initial_sa: float | None
    final_smiles: str
    final_logp: float | None
    final_qed: float | None
    final_tanimoto: float | None
    final_sa: float | None
    final_utility: float
    success: bool
    logp_ok: bool
    qed_ok: bool
    tanimoto_ok: bool
    sa_ok: bool
    n_steps: int
    action_sequence: str
    status: str
    elapsed_seconds: float


@dataclass
class _Cfg:
    horizon: int
    logp_min: float
    logp_max: float
    m_logp: float
    qed_threshold: float
    tanimoto_threshold: float
    sa_max: float
    m_sa: float
    utility_form: str


def _props(smiles: str, lead_fp):
    logp, qed = mol_logp_qed(smiles)
    sim = tanimoto_to_lead(smiles, lead_fp)
    sa = calculate_sa(smiles)
    return logp, qed, sim, sa


def _success(cfg: _Cfg, lp, q, s, sa) -> bool:
    return binary_success_c1_sa(
        lp, q, s, sa,
        logp_min=cfg.logp_min, logp_max=cfg.logp_max,
        qed_threshold=cfg.qed_threshold, tanimoto_threshold=cfg.tanimoto_threshold,
        sa_max=cfg.sa_max,
    )


def _util(cfg: _Cfg, lp, q, s, sa) -> float:
    return poc4_joint_utility(
        lp, q, s, sa,
        logp_min=cfg.logp_min, logp_max=cfg.logp_max, m_logp=cfg.m_logp,
        qed_threshold=cfg.qed_threshold, tanimoto_threshold=cfg.tanimoto_threshold,
        sa_max=cfg.sa_max, m_sa=cfg.m_sa, utility_form=cfg.utility_form,
    )


def _ok_flags(cfg: _Cfg, lp, q, s, sa):
    return (
        lp is not None and cfg.logp_min <= lp <= cfg.logp_max,
        q is not None and q >= cfg.qed_threshold,
        s is not None and s >= cfg.tanimoto_threshold,
        sa is not None and sa <= cfg.sa_max,
    )


def run_informed_greedy(smiles: str, validator: Poc2ActionValidator, cfg: _Cfg) -> SearchResult:
    t0 = time.perf_counter()
    lead_fp = get_morgan_fingerprint(smiles)
    init = _props(smiles, lead_fp)
    start = canonical_smiles(smiles) or smiles
    current = start
    visited: set[str] = {start}
    actions: list[str] = []
    status = "completed"

    if _success(cfg, *init):
        flags = _ok_flags(cfg, *init)
        return SearchResult(
            "greedy", smiles, *init, current, *init, _util(cfg, *init), True,
            *flags, 0, "", status, time.perf_counter() - t0,
        )

    for _ in range(cfg.horizon):
        successors = enumerate_valid_successors(current, validator)
        best = None
        for label, cand in successors:
            if cand in visited:
                continue
            props = _props(cand, lead_fp)
            u = _util(cfg, *props)
            key = (u, props[2] if props[2] is not None else -1.0, cand)
            if best is None or key > best[0]:
                best = (key, label, cand, props)
        if best is None:
            status = "stagnated"
            break
        _key, label, cand, props = best
        current = cand
        visited.add(cand)
        actions.append(label)
        if _success(cfg, *props):
            break

    final = _props(current, lead_fp)
    flags = _ok_flags(cfg, *final)
    return SearchResult(
        "greedy", smiles, *init, current, *final, _util(cfg, *final),
        _success(cfg, *final), *flags, len(actions), " | ".join(actions),
        status, time.perf_counter() - t0,
    )


@dataclass
class _BeamNode:
    smiles: str
    actions: list[str] = field(default_factory=list)
    visited: set[str] = field(default_factory=set)
    utility: float = 0.0
    logp: float | None = None
    qed: float | None = None
    tanimoto: float | None = None
    sa: float | None = None


def run_beam_search(
    smiles: str, validator: Poc2ActionValidator, cfg: _Cfg, *, beam_k: int, timeout_seconds: float,
) -> SearchResult:
    t0 = time.perf_counter()
    lead_fp = get_morgan_fingerprint(smiles)
    init = _props(smiles, lead_fp)
    init_u = _util(cfg, *init)
    start = canonical_smiles(smiles) or smiles

    if _success(cfg, *init):
        flags = _ok_flags(cfg, *init)
        return SearchResult(
            f"beam_k{beam_k}", smiles, *init, start, *init, init_u, True,
            *flags, 0, "", "completed", time.perf_counter() - t0,
        )

    root = _BeamNode(start, [], {start}, init_u, *init)
    beam: list[_BeamNode] = [root]
    best = root
    timed_out = False

    def node_ok(n: _BeamNode) -> bool:
        return _success(cfg, n.logp, n.qed, n.tanimoto, n.sa)

    for _depth in range(cfg.horizon):
        if time.perf_counter() - t0 > timeout_seconds:
            timed_out = True
            break
        if any(node_ok(n) for n in beam):
            break

        candidates: list[_BeamNode] = []
        seen_at_depth: set[str] = set()
        for node in beam:
            if time.perf_counter() - t0 > timeout_seconds:
                timed_out = True
                break
            for label, cand in enumerate_valid_successors(node.smiles, validator):
                if cand in node.visited or cand in seen_at_depth:
                    continue
                seen_at_depth.add(cand)
                lp, q, s, sa = _props(cand, lead_fp)
                u = _util(cfg, lp, q, s, sa)
                child = _BeamNode(
                    cand, node.actions + [label], node.visited | {cand}, u, lp, q, s, sa
                )
                candidates.append(child)
                if node_ok(child) and not node_ok(best):
                    best = child
                elif u > best.utility and not node_ok(best):
                    best = child
            if timed_out:
                break

        if timed_out or not candidates:
            break

        candidates.sort(
            key=lambda n: (
                node_ok(n),
                n.utility,
                (n.tanimoto if n.tanimoto is not None else -1.0),
                -len(n.actions),
            ),
            reverse=True,
        )
        beam = candidates[:beam_k]
        for n in beam:
            if node_ok(n):
                best = n
            elif n.utility > best.utility and not node_ok(best):
                best = n

    success_nodes = [n for n in beam if node_ok(n)]
    chosen = min(success_nodes, key=lambda n: len(n.actions)) if success_nodes else best
    success = node_ok(chosen)
    status = "timeout" if timed_out and not success else "completed"
    flags = _ok_flags(cfg, chosen.logp, chosen.qed, chosen.tanimoto, chosen.sa)
    return SearchResult(
        f"beam_k{beam_k}", smiles, *init, chosen.smiles,
        chosen.logp, chosen.qed, chosen.tanimoto, chosen.sa, chosen.utility, success,
        *flags, len(chosen.actions), " | ".join(chosen.actions),
        status, time.perf_counter() - t0,
    )


def result_to_row(r: SearchResult) -> dict[str, Any]:
    def fmt(x: float | None) -> str:
        return "" if x is None else f"{x:.6f}"

    return {
        "method": r.method,
        "smiles_original": r.smiles_original,
        "initial_logp": fmt(r.initial_logp),
        "initial_qed": fmt(r.initial_qed),
        "initial_tanimoto": fmt(r.initial_tanimoto),
        "initial_sa": fmt(r.initial_sa),
        "final_smiles": r.final_smiles,
        "final_logp": fmt(r.final_logp),
        "final_qed": fmt(r.final_qed),
        "final_tanimoto": fmt(r.final_tanimoto),
        "final_sa": fmt(r.final_sa),
        "final_utility": f"{r.final_utility:.6f}",
        "success": r.success,
        "logp_ok": r.logp_ok,
        "qed_ok": r.qed_ok,
        "tanimoto_ok": r.tanimoto_ok,
        "sa_ok": r.sa_ok,
        "n_steps": r.n_steps,
        "action_sequence": r.action_sequence,
        "status": r.status,
        "elapsed_seconds": f"{r.elapsed_seconds:.4f}",
    }


def _write_csv(path: Path, results: list[SearchResult], header_comment: str) -> None:
    if not results:
        return
    fieldnames = list(result_to_row(results[0]).keys())
    with path.open("w", encoding="utf-8", newline="") as f:
        f.write(header_comment + "\n")
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for r in results:
            w.writerow(result_to_row(r))


def _git(*args: str) -> str:
    try:
        return subprocess.check_output(
            ["git", *args], cwd=str(_REPO_ROOT), stderr=subprocess.DEVNULL
        ).decode().strip()
    except Exception as exc:
        return f"<git error: {exc}>"


def write_reproducibility(out_dir: Path, args: argparse.Namespace) -> None:
    run_info = {
        "git_head": _git("rev-parse", "HEAD"),
        "git_status_porcelain": _git("status", "--porcelain"),
        "git_branch": _git("rev-parse", "--abbrev-ref", "HEAD"),
        "python": sys.version,
        "argv": sys.argv,
        "args": vars(args),
    }
    (out_dir / "poc4_run_info.json").write_text(
        json.dumps(run_info, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    (out_dir / "poc4_config.yaml").write_text(
        "\n".join(f"{k}: {v}" for k, v in vars(args).items()) + "\n", encoding="utf-8"
    )
    snippets = [
        "# Snapshot de reprodutibilidade — funções críticas poc4 C1+SA\n",
        inspect.getsource(poc4_joint_utility),
        inspect.getsource(f_sa),
        inspect.getsource(binary_success_c1_sa),
        inspect.getsource(calculate_sa),
    ]
    (out_dir / "poc4_critical_source_snapshot.py").write_text(
        "\n\n".join(snippets), encoding="utf-8"
    )


def _pct(n: int, total: int) -> float:
    return 100.0 * n / total if total else 0.0


def _dist(vals: list[float]) -> str:
    if not vals:
        return "n=0"
    vs = sorted(vals)
    std = statistics.stdev(vals) if len(vals) > 1 else 0.0
    return (
        f"n={len(vals)} mean={statistics.mean(vals):.4f} std={std:.4f} "
        f"median={statistics.median(vals):.4f} min={vs[0]:.4f} max={vs[-1]:.4f}"
    )


def decide_scenario(g_rate: float, beam_rates: dict[int, float]) -> str:
    best_beam = max(beam_rates.values()) if beam_rates else 0.0
    if g_rate < 5.0 and best_beam < 5.0:
        return (
            "CENARIO A: Greedy e Beam ~0% (<5%) → critério/espaço inviável nesta forma; "
            "NÃO prosseguir sem revisão humana."
        )
    if g_rate < 40.0 and best_beam >= g_rate + 20.0 and best_beam >= 30.0:
        return (
            "CENARIO B: Greedy baixo (<40%) e Beam >= Greedy+20pp e Beam >= 30% → "
            "evidência de vale de planejamento (ainda requer decisão humana)."
        )
    if abs(best_beam - g_rate) < 20.0:
        return (
            "CENARIO C: Greedy e Beam semelhantes (|Δ|<20pp) → sem vantagem detectável "
            "de busca profunda; reportar honestamente."
        )
    return (
        "CENARIO MISTO: diferença existe mas não casa limpa com A/B/C. "
        "Revisar números brutos antes de decidir."
    )


def write_report(
    path: Path, *, greedy: list[SearchResult], beam_by_k: dict[int, list[SearchResult]],
    args: argparse.Namespace, isolation_notes: list[str], wall_total: float,
) -> None:
    g_n = len(greedy)
    g_ok = sum(1 for r in greedy if r.success)
    g_rate = _pct(g_ok, g_n)
    beam_rates = {k: _pct(sum(1 for r in rs if r.success), len(rs)) for k, rs in beam_by_k.items()}

    init_ok = sum(1 for r in greedy if _success(
        _Cfg(0, args.logp_min, args.logp_max, 0, args.qed_threshold, args.tanimoto_threshold,
             args.sa_max, 0, "product"),
        r.initial_logp, r.initial_qed, r.initial_tanimoto, r.initial_sa,
    ))

    # Comparação com C1 sem SA (referência histórica poc2_c1)
    ref_c1 = {
        "zinc": {"greedy": 66.0, "beam10": 86.7},
        "dopamine": {"greedy": 70.0, "beam10": 93.3},
    }
    csv_l = str(args.test_csv).lower()
    ref_tag = "zinc" if "zinc" in csv_l else ("dopamine" if "dopamine" in csv_l else None)

    lines = [
        "poc4_reachability_c1_sa_lameijer9_report.txt",
        "=" * 72,
        "TESTE DE ALCANÇABILIDADE — Lameijer-9 × C1 endurecido (+SA)",
        "Critério: LogP∈[2,3] ∧ QED≥0.75 ∧ Tan≥0.70 ∧ SA≤4.0",
        "=" * 72,
        "",
        "ISOLAMENTO:",
        *[f"  - {n}" for n in isolation_notes],
        "",
        "PARÂMETROS (fixados a priori):",
        f"  test_csv         = {args.test_csv}",
        f"  n_molecules      = {g_n}",
        f"  beam_n_molecules = {args.beam_n_molecules}",
        f"  horizon T        = {args.horizon}",
        f"  LogP band        = [{args.logp_min}, {args.logp_max}]  (M_LogP={args.m_logp})",
        f"  QED threshold    = {args.qed_threshold}",
        f"  Tanimoto thresh  = {args.tanimoto_threshold}",
        f"  SA max           = {args.sa_max}  (M_SA={args.m_sa})",
        f"  beam_k           = {args.beam_k}",
        f"  beam_timeout_s   = {args.beam_timeout_seconds}",
        f"  utility_form     = {args.utility_form}",
        "",
        "UTILIDADE: U = f_LogP * f_QED * f_Tanimoto * f_SA (product).",
        "  Sucesso binário = limiares BRUTOS das quatro condições (não U).",
        "  SA Score = rdkit.Contrib.SA_Score (via poc4_sa_score).",
        "  Tanimoto = Morgan r=2, 2048 bits vs lead.",
        "",
        f"Já sucesso no estado inicial: {init_ok}/{g_n}",
        "",
        "RESULTADOS — GREEDY INFORMADO:",
        f"  Sweet spot C1+SA: {g_ok}/{g_n} = {g_rate:.2f}%",
        f"  LogP OK final:    {_pct(sum(1 for r in greedy if r.logp_ok), g_n):.1f}%",
        f"  QED OK final:     {_pct(sum(1 for r in greedy if r.qed_ok), g_n):.1f}%",
        f"  Tan OK final:     {_pct(sum(1 for r in greedy if r.tanimoto_ok), g_n):.1f}%",
        f"  SA OK final:      {_pct(sum(1 for r in greedy if r.sa_ok), g_n):.1f}%",
        f"  u(s_T): {_dist([r.final_utility for r in greedy])}",
        f"  tempo/mol: {_dist([r.elapsed_seconds for r in greedy])} s",
        f"  tempo total greedy: {sum(r.elapsed_seconds for r in greedy):.2f} s",
        "",
    ]

    if ref_tag:
        lines += [
            f"REFERÊNCIA C1 SEM SA (poc2_c1_{ref_tag}, mesmo dataset/protocolo):",
            f"  Greedy {ref_c1[ref_tag]['greedy']}% | Beam k=10 {ref_c1[ref_tag]['beam10']}%",
            f"  Δ Greedy (C1+SA − C1): {(g_rate - ref_c1[ref_tag]['greedy']):+.2f} pp",
            "",
        ]

    for k in sorted(beam_by_k):
        rs = beam_by_k[k]
        b_n = len(rs)
        b_ok = sum(1 for r in rs if r.success)
        b_to = sum(1 for r in rs if r.status == "timeout")
        lines += [
            f"RESULTADOS — BEAM k={k} (subconjunto de {b_n}):",
            f"  Sweet spot C1+SA: {b_ok}/{b_n} = {beam_rates[k]:.2f}%  (timeouts={b_to})",
            f"  SA OK final: {_pct(sum(1 for r in rs if r.sa_ok), b_n):.1f}%",
            f"  u(s_T): {_dist([r.final_utility for r in rs])}",
            f"  tempo/mol: {_dist([r.elapsed_seconds for r in rs])} s",
            f"  tempo total beam k={k}: {sum(r.elapsed_seconds for r in rs):.2f} s",
            f"  Δ (Beam − Greedy) pp: {(beam_rates[k] - g_rate):+.2f}",
            "",
        ]

    lines += [
        "CRITÉRIO DE DECISÃO (documentado; NÃO executado automaticamente):",
        f"  {decide_scenario(g_rate, beam_rates)}",
        "",
        f"TEMPO DE PAREDE TOTAL: {wall_total:.2f} s",
        "",
        "Arquivos (prefixo poc4_):",
        "  Evaluation/poc4_sa_score.py",
        "  Evaluation/poc4_reachability_c1_sa_lameijer9.py",
        f"  {args.output_dir}/poc4_reachability_greedy_results.csv",
        f"  {args.output_dir}/poc4_reachability_beam_results.csv",
        f"  {args.output_dir}/poc4_reachability_c1_sa_lameijer9_report.txt",
        "=" * 72,
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="poc4 C1+SA Lameijer-9 reachability Greedy vs Beam (CPU only)."
    )
    p.add_argument(
        "--test_csv",
        default=str(_REPO_ROOT / "dataset/CV-5-ScaffoldSplit-v2/Zinc_1000_TST_fold1.csv"),
    )
    p.add_argument("--n_molecules", type=int, default=50)
    p.add_argument("--horizon", type=int, default=DEFAULT_HORIZON)
    p.add_argument("--beam_k", type=int, nargs="+", default=[10, 20])
    p.add_argument("--beam_n_molecules", type=int, default=15)
    p.add_argument("--beam_timeout_seconds", type=float, default=45.0)
    p.add_argument("--logp_min", type=float, default=DEFAULT_LOGP_MIN)
    p.add_argument("--logp_max", type=float, default=DEFAULT_LOGP_MAX)
    p.add_argument("--m_logp", type=float, default=DEFAULT_M_LOGP)
    p.add_argument("--qed_threshold", type=float, default=DEFAULT_QED_THRESHOLD)
    p.add_argument("--tanimoto_threshold", type=float, default=DEFAULT_TANIMOTO_THRESHOLD)
    p.add_argument("--sa_max", type=float, default=DEFAULT_SA_MAX)
    p.add_argument("--m_sa", type=float, default=DEFAULT_M_SA)
    p.add_argument("--utility_form", choices=["product", "weighted"], default="product")
    p.add_argument("--min_ring_size", type=int, default=5)
    p.add_argument("--max_ring_size", type=int, default=8)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument(
        "--output_dir",
        default=str(_REPO_ROOT / "Evaluation" / "results" / "poc4_c1_sa_zinc"),
    )
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    wall0 = time.perf_counter()

    print("=" * 72)
    print("POC4 REACHABILITY — C1 + SA≤4 × Lameijer-9")
    print("=" * 72)
    isolation_notes = check_isolation()
    for n in isolation_notes:
        print(f"  {n}")
    # Smoke SA
    _ = calculate_sa("CCO")
    isolation_notes.append("poc4_sa_score.calculate_sa('CCO') OK")
    print("  poc4_sa_score OK")
    print()

    out_dir = Path(args.output_dir).resolve()
    batch_dir = (_REPO_ROOT / "batch_runs_scaffold_zinc_full").resolve()
    if str(out_dir) == str(batch_dir) or str(out_dir).startswith(str(batch_dir) + os.sep):
        raise SystemExit(f"RECUSADO: output_dir não pode ficar dentro de {batch_dir}")
    out_dir.mkdir(parents=True, exist_ok=True)

    smiles_all = getSmilesFromFile(args.test_csv)
    if not smiles_all:
        raise SystemExit(f"Nenhum SMILES em {args.test_csv}")

    n_greedy = min(args.n_molecules, len(smiles_all))
    greedy_pool = smiles_all[:n_greedy]
    beam_pool = greedy_pool[: min(args.beam_n_molecules, len(greedy_pool))]

    validator = Poc2ActionValidator(min_ring_size=args.min_ring_size, max_ring_size=args.max_ring_size)
    cfg = _Cfg(
        horizon=args.horizon,
        logp_min=args.logp_min, logp_max=args.logp_max, m_logp=args.m_logp,
        qed_threshold=args.qed_threshold, tanimoto_threshold=args.tanimoto_threshold,
        sa_max=args.sa_max, m_sa=args.m_sa, utility_form=args.utility_form,
    )

    print(
        f"Pool greedy={len(greedy_pool)} beam={len(beam_pool)} T={args.horizon} "
        f"C1+SA: LogP[{args.logp_min},{args.logp_max}] QED≥{args.qed_threshold} "
        f"Tan≥{args.tanimoto_threshold} SA≤{args.sa_max}"
    )
    print()
    write_reproducibility(out_dir, args)

    greedy: list[SearchResult] = []
    print("--- Greedy informado ---")
    for i, smi in enumerate(greedy_pool, start=1):
        r = run_informed_greedy(smi, validator, cfg)
        greedy.append(r)
        if i % 5 == 0 or i == len(greedy_pool):
            ok = sum(1 for x in greedy if x.success)
            print(
                f"  [{i}/{len(greedy_pool)}] success={_pct(ok, i):.1f}% "
                f"u={r.final_utility:.3f} sa={r.final_sa} steps={r.n_steps} t={r.elapsed_seconds:.2f}s"
            )

    beam_by_k: dict[int, list[SearchResult]] = {}
    for k in args.beam_k:
        print(f"--- Beam k={k} ---")
        rs: list[SearchResult] = []
        for i, smi in enumerate(beam_pool, start=1):
            r = run_beam_search(
                smi, validator, cfg, beam_k=k, timeout_seconds=args.beam_timeout_seconds,
            )
            rs.append(r)
            print(
                f"  [{i}/{len(beam_pool)}] success={r.success} status={r.status} "
                f"u={r.final_utility:.3f} sa={r.final_sa} steps={r.n_steps} t={r.elapsed_seconds:.2f}s"
            )
        beam_by_k[k] = rs

    _write_csv(
        out_dir / "poc4_reachability_greedy_results.csv", greedy,
        "# poc4 Lameijer-9 | GREEDY | C1+SA | LogP∧QED∧Tan∧SA≤4",
    )
    all_beam = [r for rs in beam_by_k.values() for r in rs]
    _write_csv(
        out_dir / "poc4_reachability_beam_results.csv", all_beam,
        "# poc4 Lameijer-9 | BEAM | C1+SA | LogP∧QED∧Tan∧SA≤4",
    )

    wall_total = time.perf_counter() - wall0
    report_path = out_dir / "poc4_reachability_c1_sa_lameijer9_report.txt"
    write_report(
        report_path, greedy=greedy, beam_by_k=beam_by_k, args=args,
        isolation_notes=isolation_notes, wall_total=wall_total,
    )

    print()
    print(f"Greedy CSV: {out_dir / 'poc4_reachability_greedy_results.csv'}")
    print(f"Beam CSV:   {out_dir / 'poc4_reachability_beam_results.csv'}")
    print(f"Report:     {report_path}")
    print(f"Wall:       {wall_total:.1f}s")
    print()
    print(report_path.read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
