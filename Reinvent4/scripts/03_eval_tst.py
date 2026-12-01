#!/usr/bin/env python
"""Sampling Mol2Mol no TST + scoring C1+SA por lead (best-of-samples)."""

from __future__ import annotations

import argparse
import csv
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_ROOT))

from rdkit import RDLogger

RDLogger.DisableLog("rdApp.*")

from src.c1_sa_scoring import (
    LOGP_MAX,
    LOGP_MIN,
    QED_THRESHOLD,
    SA_MAX,
    TANIMOTO_THRESHOLD,
    joint_desirability,
    score_vs_lead,
    summarize_rates,
)
from src.paths import LOGS_DIR, RESULTS_DIR, add_run_id_arg, get_run_paths
from src.toml_templates import write_eval_toml


def _find_reinvent() -> str:
    env = os.environ.get("REINVENT_BIN")
    if env and Path(env).is_file():
        return env
    which = shutil.which("reinvent")
    if which:
        return which
    candidate = Path.home() / "miniforge3/envs/reinvent4/bin/reinvent"
    if candidate.is_file():
        return str(candidate)
    raise SystemExit("CLI `reinvent` não encontrado. conda activate reinvent4")


def main() -> None:
    ap = argparse.ArgumentParser()
    add_run_id_arg(ap)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--num-smiles", type=int, default=None)
    ap.add_argument("--device", type=str, default=None)
    ap.add_argument("--model", type=Path, default=None)
    ap.add_argument("--skip-sample", action="store_true", help="Só re-score CSV existente")
    args = ap.parse_args()

    rp = get_run_paths(args.run_id)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    out_dir = rp.results_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    model = args.model or rp.agent_chkpt
    if not args.skip_sample:
        if not model.is_file():
            raise SystemExit(f"Modelo/checkpoint ausente: {model}")
        if not rp.tst_smi.is_file():
            raise SystemExit(f"Falta {rp.tst_smi}")

        # Reescreve eval toml se knobs passados
        if args.num_smiles is not None or args.device is not None or args.model is not None:
            from src.paths import DEFAULT_DEVICE

            write_eval_toml(
                rp.eval_toml,
                model_file=model.resolve(),
                smiles_file=rp.tst_smi.resolve(),
                output_file=rp.eval_csv.resolve(),
                json_out=rp.eval_json.resolve(),
                device=args.device or DEFAULT_DEVICE,
                num_smiles=args.num_smiles or 32,
            )
        elif not rp.eval_toml.is_file():
            raise SystemExit(f"Falta {rp.eval_toml} — rode 01_write_configs.py")

        reinvent = _find_reinvent()
        cmd = [
            reinvent,
            "-s",
            str(args.seed),
            "-l",
            str(rp.eval_log),
            str(rp.eval_toml),
        ]
        print("CMD:", " ".join(cmd))
        t0 = time.time()
        proc = subprocess.run(cmd, cwd=str(_ROOT))
        sample_wall = time.time() - t0
        if proc.returncode != 0:
            raise SystemExit(f"sampling falhou; veja {rp.eval_log}")
    else:
        sample_wall = 0.0
        if not rp.eval_csv.is_file():
            raise SystemExit(f"Falta {rp.eval_csv}")

    t1 = time.time()
    with rp.eval_csv.open(newline="", encoding="utf-8") as fh:
        rows_in = list(csv.DictReader(fh))

    # Colunas típicas REINVENT sampling Mol2Mol: SMILES, Input_SMILES, ...
    smi_key = "SMILES" if rows_in and "SMILES" in rows_in[0] else None
    lead_key = "Input_SMILES" if rows_in and "Input_SMILES" in rows_in[0] else None
    if smi_key is None:
        raise SystemExit(f"CSV sem coluna SMILES: {rp.eval_csv}")

    by_lead: dict[str, list[dict]] = {}
    for r in rows_in:
        smi = (r.get(smi_key) or "").strip()
        if not smi:
            continue
        lead = (r.get(lead_key) or "").strip() if lead_key else ""
        if not lead:
            lead = "__pool__"
        by_lead.setdefault(lead, []).append(r)

    # Leads do TST (ordem do arquivo)
    tst_leads = [ln.strip() for ln in rp.tst_smi.read_text().splitlines() if ln.strip()]

    best_rows = []
    identity_rows = []
    all_scored = []

    for lead in tst_leads:
        id_score = score_vs_lead(lead, lead)
        identity_rows.append(
            {
                "lead": lead,
                "success": int(id_score.success),
                "logp_ok": int(id_score.logp_ok),
                "qed_ok": int(id_score.qed_ok),
                "tan_ok": int(id_score.tan_ok),
                "sa_ok": int(id_score.sa_ok),
                "logp": id_score.logp,
                "qed": id_score.qed,
                "tanimoto": id_score.tanimoto,
                "sa": id_score.sa,
            }
        )

        cands = by_lead.get(lead, [])
        # também tenta match canônico frouxo se Input_SMILES diferir
        if not cands:
            for k, v in by_lead.items():
                if k == lead:
                    cands = v
                    break

        best = None
        best_des = -1.0
        for r in cands:
            smi = r[smi_key].strip()
            sc = score_vs_lead(smi, lead)
            des = joint_desirability(sc)
            all_scored.append(
                {
                    "lead": lead,
                    "smiles": smi,
                    "desirability": des,
                    "success": int(sc.success),
                    "logp": sc.logp,
                    "qed": sc.qed,
                    "tanimoto": sc.tanimoto,
                    "sa": sc.sa,
                }
            )
            if des > best_des:
                best_des = des
                best = sc

        if best is None:
            best_rows.append(
                {
                    "agent": "REINVENT4_Mol2Mol",
                    "smiles": lead,
                    "final_smiles": "",
                    "final_logp": None,
                    "final_qed": None,
                    "final_tanimoto": None,
                    "final_sa": None,
                    "success": False,
                    "n_candidates": 0,
                    "desirability": 0.0,
                    "logp_ok": 0,
                    "qed_ok": 0,
                    "tan_ok": 0,
                    "sa_ok": 0,
                }
            )
        else:
            best_rows.append(
                {
                    "agent": "REINVENT4_Mol2Mol",
                    "smiles": lead,
                    "final_smiles": best.smiles,
                    "final_logp": best.logp,
                    "final_qed": best.qed,
                    "final_tanimoto": best.tanimoto,
                    "final_sa": best.sa,
                    "success": bool(best.success),
                    "n_candidates": len(cands),
                    "desirability": best_des,
                    "logp_ok": int(best.logp_ok),
                    "qed_ok": int(best.qed_ok),
                    "tan_ok": int(best.tan_ok),
                    "sa_ok": int(best.sa_ok),
                }
            )

    score_wall = time.time() - t1
    rates = summarize_rates(best_rows)
    id_rates = summarize_rates(identity_rows)

    def _write(path: Path, rows: list[dict]) -> None:
        if not rows:
            path.write_text("", encoding="utf-8")
            return
        with path.open("w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)

    _write(out_dir / "eval_results.csv", best_rows)
    _write(out_dir / "per_lead_identity.csv", identity_rows)
    _write(out_dir / "all_scored.csv", all_scored)

    n = int(rates.get("n", 0))
    report = f"""========================================================================
REINVENT4 Mol2Mol baseline — C1+SA  run_id={args.run_id}
Sucesso: LogP∈[{LOGP_MIN},{LOGP_MAX}] ∧ QED≥{QED_THRESHOLD} ∧ Tan≥{TANIMOTO_THRESHOLD} ∧ SA≤{SA_MAX}
========================================================================

model       = {model}
tst_smi     = {rp.tst_smi}
n_leads     = {n}
eval_csv    = {rp.eval_csv}
seed        = {args.seed}

TAXA C1+SA (held-out TST):
  Identity (lead sem alteração) : {int(id_rates.get('success_rate', 0)*n)}/{n} = {100*id_rates.get('success_rate', 0):.2f}%
  REINVENT (best-of-samples/lead): {int(rates.get('success_rate', 0)*n)}/{n} = {100*rates.get('success_rate', 0):.2f}%

PROPRIEDADES FINAIS — best por lead:
  LogP OK : {100*rates.get('logp_ok_rate', 0):.1f}%
  QED OK  : {100*rates.get('qed_ok_rate', 0):.1f}%
  Tan OK  : {100*rates.get('tan_ok_rate', 0):.1f}%
  SA OK   : {100*rates.get('sa_ok_rate', 0):.1f}%

TEMPO:
  sampling : {sample_wall:.1f}s
  scoring  : {score_wall:.1f}s
  parede   : {sample_wall + score_wall:.1f}s

LIMITAÇÕES:
  - Mol2Mol = geração condicionada a lead, não refinamento Lameijer.
  - RL otimiza LogP+QED+SA; Tan só na eval vs Input_SMILES.
  - Seeds de treino: ver prepare_meta (TRN filtrado ao vocabulário Mol2Mol).

Arquivos:
  {out_dir / 'eval_results.csv'}
  {out_dir / 'eval_report.txt'}
  {out_dir / 'run_info.json'}
"""
    (out_dir / "eval_report.txt").write_text(report, encoding="utf-8")
    info = {
        "run_id": args.run_id,
        "model": str(model),
        "n_leads": n,
        "rates": rates,
        "identity_rates": id_rates,
        "sample_wall_seconds": sample_wall,
        "score_wall_seconds": score_wall,
        "eval_csv": str(rp.eval_csv),
        "out_dir": str(out_dir),
    }
    (out_dir / "run_info.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    print(report)


if __name__ == "__main__":
    main()
