#!/usr/bin/env python
"""Eval fragment/scaffold-conditioned (Graph Transformer) no TST fold1 × C1+SA.

Para cada lead:
  1) Extrai fragmento de condicionamento (Murcko / BRICS / lead)
  2) Gera N candidatos com GraphTransformer.generate(input_frags=[frag])
  3) Escolhe o melhor por desirability C1+SA vs o lead

Usa só API stock DrugEx. Não altera o baseline RNN.
"""

from __future__ import annotations

import argparse
import csv
import json
import multiprocessing as mp
import os
import signal
import sys
import time
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")

import torch

torch.set_num_threads(2)

_DRUGEX = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_DRUGEX))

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
from src.device_utils import device_label
from src.config import add_config_arg, pick, resolve_config
from src.frag_utils import conditioning_fragment
from src.paths import (
    GRAPH_PRETRAINED_PKG,
    GRAPH_PRETRAINED_VOCAB,
    add_run_id_arg,
    default_tst_csv,
    get_run_paths,
)


def _load_leads(path: Path) -> list[str]:
    import pandas as pd

    df = pd.read_csv(path)
    col = "SMILES" if "SMILES" in df.columns else df.columns[0]
    return [str(x).strip() for x in df[col].tolist() if str(x).strip()]


def _generate_once(agent, frag: str, n_per_lead: int, batch_size: int) -> tuple[list[str], str | None]:
    try:
        gen_df = agent.generate(
            input_frags=[frag],
            num_samples=n_per_lead,
            batch_size=min(batch_size, n_per_lead),
            n_proc=1,
            drop_duplicates=True,
            drop_invalid=True,
            progress=False,
        )
        return [str(s) for s in gen_df["SMILES"].tolist()], None
    except Exception as exc:
        return [], str(exc)


def _generate_worker(
    model_path: str,
    vocab_path: str,
    seed: int,
    conn,
) -> None:
    """Filho: carrega o Graph Transformer e atende pedidos generate(). Mata-se com o processo."""
    try:
        os.setsid()
    except Exception:
        pass
    os.environ.setdefault("OMP_NUM_THREADS", "2")
    os.environ.setdefault("MKL_NUM_THREADS", "2")
    import torch

    torch.set_num_threads(2)
    from drugex.data.corpus.vocabulary import VocGraph
    from drugex.training.generators import GraphTransformer
    from src.device_utils import resolve_gpus

    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    voc = VocGraph.fromFile(vocab_path)
    agent = GraphTransformer(voc_trg=voc, use_gpus=resolve_gpus(True))
    agent.loadStatesFromFile(model_path)
    conn.send("ready")
    while True:
        msg = conn.recv()
        if msg is None:
            break
        frag, n_per_lead, batch_size = msg
        conn.send(_generate_once(agent, frag, n_per_lead, batch_size))


class GenerateWorker:
    """Processo filho com o modelo na GPU; terminate() se generate() exceder o timeout."""

    def __init__(self, model_path: Path, vocab_path: Path, seed: int, ready_s: int = 45):
        self.model_path = str(model_path)
        self.vocab_path = str(vocab_path)
        self.seed = seed
        self.ready_s = ready_s
        self.ctx = mp.get_context("spawn")
        self.proc = None
        self.conn = None
        self._start()

    def _start(self) -> None:
        self.close()
        parent, child = self.ctx.Pipe()
        self.conn = parent
        # daemon=False: DrugEx.generate() cria processos filhos (fragment encoding).
        self.proc = self.ctx.Process(
            target=_generate_worker,
            args=(self.model_path, self.vocab_path, self.seed, child),
            daemon=False,
        )
        self.proc.start()
        child.close()
        if not self.conn.poll(self.ready_s):
            self.close()
            raise RuntimeError("worker generate() não ficou ready a tempo")
        ack = self.conn.recv()
        if ack != "ready":
            self.close()
            raise RuntimeError(f"worker unexpected ack: {ack}")

    def generate(
        self, frag: str, n_per_lead: int, batch_size: int, timeout_s: int
    ) -> tuple[list[str], str | None]:
        if self.proc is None or not self.proc.is_alive() or self.conn is None:
            self._start()
        self.conn.send((frag, n_per_lead, batch_size))
        deadline = time.time() + max(1, int(timeout_s))
        while time.time() < deadline:
            wait = min(1.0, max(0.05, deadline - time.time()))
            if self.conn.poll(wait):
                try:
                    return self.conn.recv()
                except EOFError:
                    break
            if self.proc is None or not self.proc.is_alive():
                self.close()
                self._start()
                return [], "worker died during generate()"
        print(f"  generate timeout after {timeout_s}s — a matar worker")
        self.close()
        self._start()
        return [], f"generate timeout after {timeout_s}s"

    def close(self) -> None:
        if self.conn is not None:
            try:
                self.conn.close()
            except Exception:
                pass
            self.conn = None
        proc = self.proc
        self.proc = None
        if proc is None:
            return
        pid = proc.pid
        if pid:
            try:
                os.killpg(pid, signal.SIGTERM)
            except Exception:
                if proc.is_alive():
                    proc.terminate()
        if proc.is_alive():
            proc.join(5)
        if proc.is_alive() and pid:
            try:
                os.killpg(pid, signal.SIGKILL)
            except Exception:
                proc.kill()
            proc.join(5)


def _fallback_modes(primary: str) -> list[str]:
    # Não cair automaticamente em "lead": generate(molécula inteira) pode
    # entrar em loop no encoder DrugEx (fold2 Dopamine ficou 70+ min a 100% CPU).
    order = [primary]
    for mode in ("murcko", "brics"):
        if mode not in order:
            order.append(mode)
    return order


def main() -> None:
    ap = argparse.ArgumentParser()
    add_run_id_arg(ap)
    add_config_arg(ap)
    ap.add_argument("--tst", type=Path, default=None)
    ap.add_argument(
        "--model",
        type=Path,
        default=None,
        help="Checkpoint .pkg (default: pretrained Graph; ou graph_RL via --tag rl)",
    )
    ap.add_argument(
        "--frag-mode",
        choices=("murcko", "brics", "lead"),
        default=None,
        help="Como obter o fragmento de condicionamento a partir do lead",
    )
    ap.add_argument("--n-per-lead", type=int, default=None)
    ap.add_argument("--batch-size", type=int, default=None)
    ap.add_argument(
        "--gen-timeout",
        type=int,
        default=None,
        help="Timeout em segundos por generate() (default: graph.eval.gen_timeout_s)",
    )
    ap.add_argument(
        "--lead-timeout",
        type=int,
        default=None,
        help="Timeout parede por lead (default: graph.eval.lead_timeout_s)",
    )
    ap.add_argument(
        "--eval-timeout",
        type=int,
        default=None,
        help="Timeout parede da eval inteira (default: graph.eval.eval_timeout_s)",
    )
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument(
        "--out-dir",
        type=Path,
        default=None,
        help="Default: results/<run_id>_graph_<tag>_fragcond_<fragmode>/",
    )
    ap.add_argument(
        "--tag",
        type=str,
        default="pretrained",
        help="Rótulo do experimento (pretrained|ft|rl)",
    )
    args = ap.parse_args()

    cfg = resolve_config(args)
    frag_mode = pick(args.frag_mode, cfg, "graph", "eval", "frag_mode", default="murcko")
    n_per_lead = pick(args.n_per_lead, cfg, "graph", "eval", "n_per_lead", default=20)
    batch_size = pick(args.batch_size, cfg, "graph", "eval", "batch_size", default=8)
    gen_timeout = pick(args.gen_timeout, cfg, "graph", "eval", "gen_timeout_s", default=30)
    lead_timeout = pick(args.lead_timeout, cfg, "graph", "eval", "lead_timeout_s", default=60)
    eval_timeout = pick(args.eval_timeout, cfg, "graph", "eval", "eval_timeout_s", default=900)
    seed = pick(args.seed, cfg, "seed", default=42)

    rp = get_run_paths(args.run_id)
    if args.tst is None:
        args.tst = default_tst_csv(args.run_id)
    if args.model is None:
        if args.tag == "rl":
            args.model = rp.graph_rl_pkg
        elif args.tag == "ft":
            args.model = Path(str(rp.graph_ft_prefix) + ".pkg")
        else:
            args.model = GRAPH_PRETRAINED_PKG
    if args.out_dir is None:
        args.out_dir = rp.graph_results_dir(tag=args.tag, frag_mode=frag_mode)

    if not args.model.is_file():
        raise SystemExit(f"Modelo não encontrado: {args.model}")

    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    leads = _load_leads(args.tst)
    print(
        f"run_id={args.run_id}  config={cfg['_config_path']}  "
        f"Leads TST: {len(leads)}  device={device_label()}  "
        f"frag_mode={frag_mode}  gen_timeout={gen_timeout}s  "
        f"lead_timeout={lead_timeout}s  eval_timeout={eval_timeout}s"
    )

    worker = GenerateWorker(args.model, GRAPH_PRETRAINED_VOCAB, seed)
    lead_rows = []
    best_rows = []
    gen_rows = []
    t0 = time.time()

    try:
        for i, lead in enumerate(leads):
            if time.time() - t0 > eval_timeout:
                print(f"  eval timeout after {eval_timeout}s — leads restantes = empty_gen")
                remaining = leads[i:]
                for j, smi in enumerate(remaining, start=i):
                    lead_sc = score_vs_lead(smi, smi)
                    lead_rows.append(
                        {
                            "lead_idx": j,
                            "lead_smiles": smi,
                            "cand_smiles": smi,
                            "source": "identity",
                            "frag": "",
                            "logp": lead_sc.logp,
                            "qed": lead_sc.qed,
                            "tanimoto": lead_sc.tanimoto,
                            "sa": lead_sc.sa,
                            "success": int(lead_sc.success),
                            "logp_ok": int(lead_sc.logp_ok),
                            "qed_ok": int(lead_sc.qed_ok),
                            "tan_ok": int(lead_sc.tan_ok),
                            "sa_ok": int(lead_sc.sa_ok),
                            "desirability": joint_desirability(lead_sc),
                        }
                    )
                    best_rows.append(
                        {
                            "lead_idx": j,
                            "lead_smiles": smi,
                            "cand_smiles": "",
                            "source": "eval_timeout",
                            "frag": "",
                            "logp": None,
                            "qed": None,
                            "tanimoto": None,
                            "sa": None,
                            "success": 0,
                            "logp_ok": 0,
                            "qed_ok": 0,
                            "tan_ok": 0,
                            "sa_ok": 0,
                            "desirability": 0.0,
                        }
                    )
                break

            lead_sc = score_vs_lead(lead, lead)
            lead_rows.append(
                {
                    "lead_idx": i,
                    "lead_smiles": lead,
                    "cand_smiles": lead,
                    "source": "identity",
                    "frag": "",
                    "logp": lead_sc.logp,
                    "qed": lead_sc.qed,
                    "tanimoto": lead_sc.tanimoto,
                    "sa": lead_sc.sa,
                    "success": int(lead_sc.success),
                    "logp_ok": int(lead_sc.logp_ok),
                    "qed_ok": int(lead_sc.qed_ok),
                    "tan_ok": int(lead_sc.tan_ok),
                    "sa_ok": int(lead_sc.sa_ok),
                    "desirability": joint_desirability(lead_sc),
                }
            )

            cands: list[str] = []
            frag = ""
            used_mode = frag_mode
            last_err = None
            t_lead = time.time()
            for mode in _fallback_modes(frag_mode):
                remaining = lead_timeout - (time.time() - t_lead)
                if remaining <= 1:
                    last_err = f"lead timeout after {lead_timeout}s"
                    break
                cand_frag = conditioning_fragment(lead, mode=mode)
                if not cand_frag:
                    continue
                timeout_this = min(gen_timeout, int(remaining))
                cands, err = worker.generate(
                    cand_frag, n_per_lead, batch_size, timeout_s=timeout_this
                )
                if cands:
                    frag = cand_frag
                    used_mode = mode
                    if mode != frag_mode:
                        print(f"  lead {i}: fallback {frag_mode}→{mode} (n_gen={len(cands)})")
                    break
                last_err = err
                frag = cand_frag
            if not cands:
                print(f"  lead {i}: generate failed ({last_err})")

            best = None
            best_des = -1.0
            for cand in cands:
                sc = score_vs_lead(cand, lead)
                des = joint_desirability(sc)
                gen_rows.append(
                    {
                        "lead_idx": i,
                        "lead_smiles": lead,
                        "frag": frag,
                        "cand_smiles": cand,
                        "logp": sc.logp,
                        "qed": sc.qed,
                        "tanimoto": sc.tanimoto,
                        "sa": sc.sa,
                        "success": int(sc.success),
                        "desirability": des,
                    }
                )
                if des > best_des:
                    best_des = des
                    best = sc

            if best is None:
                best_rows.append(
                    {
                        "lead_idx": i,
                        "lead_smiles": lead,
                        "cand_smiles": "",
                        "source": "empty_gen",
                        "frag": frag,
                        "logp": None,
                        "qed": None,
                        "tanimoto": None,
                        "sa": None,
                        "success": 0,
                        "logp_ok": 0,
                        "qed_ok": 0,
                        "tan_ok": 0,
                        "sa_ok": 0,
                        "desirability": 0.0,
                    }
                )
            else:
                best_rows.append(
                    {
                        "lead_idx": i,
                        "lead_smiles": lead,
                        "cand_smiles": best.smiles,
                        "source": f"graph_fragcond_best_{used_mode}",
                        "frag": frag,
                        "logp": best.logp,
                        "qed": best.qed,
                        "tanimoto": best.tanimoto,
                        "sa": best.sa,
                        "success": int(best.success),
                        "logp_ok": int(best.logp_ok),
                        "qed_ok": int(best.qed_ok),
                        "tan_ok": int(best.tan_ok),
                        "sa_ok": int(best.sa_ok),
                        "desirability": best_des,
                    }
                )

            if (i + 1) % 5 == 0 or i == 0:
                ok = sum(r["success"] for r in best_rows)
                print(
                    f"  {i+1}/{len(leads)} leads  C1+SA so far={ok}/{len(best_rows)}  n_gen={len(cands)}"
                )
    finally:
        worker.close()

    wall = time.time() - t0

    def _write(path: Path, rows: list[dict]) -> None:
        if not rows:
            return
        with path.open("w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)

    _write(args.out_dir / "per_lead_identity.csv", lead_rows)
    _write(args.out_dir / "per_lead_best.csv", best_rows)
    _write(args.out_dir / "all_generated.csv", gen_rows)

    # Formato shared_generation_metrics (1 linha / candidato)
    cand_export = [
        {"seed_smiles": r["lead_smiles"], "final_smiles": r["cand_smiles"]}
        for r in gen_rows
        if r.get("cand_smiles")
    ]
    export_path = args.out_dir / "generated_candidates.csv"
    _write(export_path, cand_export)
    # alias legado REINVENT4
    legacy_path = args.out_dir / "generated_raw.csv"
    _write(legacy_path, cand_export)

    id_sum = summarize_rates(lead_rows)
    dx_sum = summarize_rates(best_rows)
    j3 = sum(
        1
        for r in best_rows
        if r.get("logp_ok") and r.get("qed_ok") and r.get("sa_ok")
    )

    report = "\n".join(
        [
            "=" * 72,
            f"DrugEx Graph — eval fragment-conditioned × C1+SA  run_id={args.run_id}",
            "Sucesso: LogP∈[2,3] ∧ QED≥0.75 ∧ Tan≥0.70 ∧ SA≤4.0",
            "=" * 72,
            "",
            f"model       = {args.model}",
            f"tag         = {args.tag}",
            f"frag_mode   = {frag_mode}",
            f"test_csv    = {args.tst}",
            f"n_leads     = {len(leads)}",
            f"n_per_lead  = {n_per_lead}",
            f"device      = {device_label()}",
            f"seed        = {seed}",
            f"config      = {cfg['_config_path']}",
            f"timeouts    = gen {gen_timeout}s / lead {lead_timeout}s / eval {eval_timeout}s",
            "",
            "TAXA C1+SA:",
            f"  Identity : {int(id_sum.get('success_rate',0)*len(leads))}/{len(leads)} = {100*id_sum.get('success_rate',0):.2f}%",
            f"  Graph best-of-N/lead : {int(dx_sum.get('success_rate',0)*len(leads))}/{len(leads)} = {100*dx_sum.get('success_rate',0):.2f}%",
            "",
            "PROPRIEDADES (best-of-N):",
            f"  LogP OK : {100*dx_sum.get('logp_ok_rate',0):.1f}%",
            f"  QED OK  : {100*dx_sum.get('qed_ok_rate',0):.1f}%",
            f"  Tan OK  : {100*dx_sum.get('tan_ok_rate',0):.1f}%",
            f"  SA OK   : {100*dx_sum.get('sa_ok_rate',0):.1f}%",
            f"  joint LogP∧QED∧SA (sem Tan): {j3}/{len(best_rows)} = {100*j3/max(len(best_rows),1):.1f}%",
            "",
            f"TEMPO parede: {wall:.1f}s ({wall/60:.2f} min)",
            "",
            "NOTA: Similaridade entra via condicionamento (lead≈Mol2Mol; fallback murcko/brics).",
            "Tan≥0.70 continua critério de eval vs lead; não é reward explícito no RL.",
            "=" * 72,
            "",
        ]
    )
    (args.out_dir / "drugex_graph_fragcond_report.txt").write_text(report, encoding="utf-8")
    print(report)

    run_info = {
        "run_id": args.run_id,
        "config": cfg["_config_path"],
        "model": str(args.model),
        "tag": args.tag,
        "frag_mode": frag_mode,
        "tst": str(args.tst),
        "n_leads": len(leads),
        "n_per_lead": n_per_lead,
        "device": device_label(),
        "wall_seconds": wall,
        "gen_timeout_s": gen_timeout,
        "lead_timeout_s": lead_timeout,
        "eval_timeout_s": eval_timeout,
        "identity_summary": id_sum,
        "graph_summary": dx_sum,
        "joint3_count": j3,
        "n_candidates_export": len(cand_export),
        "generated_candidates_csv": str(export_path),
        "criteria": {
            "logp": [LOGP_MIN, LOGP_MAX],
            "qed": QED_THRESHOLD,
            "tanimoto": TANIMOTO_THRESHOLD,
            "sa_max": SA_MAX,
        },
    }
    (args.out_dir / "drugex_graph_fragcond_run_info.json").write_text(
        json.dumps(run_info, indent=2), encoding="utf-8"
    )


if __name__ == "__main__":
    main()
