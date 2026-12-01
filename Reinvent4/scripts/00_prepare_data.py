#!/usr/bin/env python
"""Exporta TRN/TST fold → .smi sob Reinvent4/data (origem CSV só leitura)."""

from __future__ import annotations

import argparse
import csv
import random
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_ROOT))

from src.paths import (
    DEFAULT_PRIOR,
    RAW_DIR,
    add_run_id_arg,
    get_run_paths,
    make_run_id,
    parse_run_id,
    resolve_split_csvs,
)


def _clean_smiles(raw: str) -> str | None:
    """Remove sal ('.' / '|') — fica o maior fragmento; valida RDKit (Mol2Mol)."""
    smi = (raw or "").strip()
    if not smi or smi.upper() == "SMILES":
        return None
    if "|" in smi:
        smi = smi.split("|", 1)[0].strip()
    try:
        from rdkit import Chem

        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            return None
        # Desalting: maior fragmento por nº de átomos pesados
        frags = Chem.GetMolFrags(mol, asMols=True, sanitizeFrags=True)
        if not frags:
            return None
        mol = max(frags, key=lambda m: m.GetNumHeavyAtoms())
        return Chem.MolToSmiles(mol)
    except Exception:
        return None


def _read_smiles(csv_path: Path) -> list[str]:
    rows: list[str] = []
    with csv_path.open(newline="", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        if not reader.fieldnames or "SMILES" not in reader.fieldnames:
            fh.seek(0)
            plain = csv.reader(fh)
            next(plain, None)
            for r in plain:
                if r:
                    cleaned = _clean_smiles(r[0])
                    if cleaned:
                        rows.append(cleaned)
            return rows
        for r in reader:
            cleaned = _clean_smiles(r.get("SMILES") or "")
            if cleaned:
                rows.append(cleaned)
    return rows


def _write_smi(path: Path, smiles: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for s in smiles:
            fh.write(s + "\n")


def _load_allowed_tokens(prior: Path):
    """Tokens do prior Mol2Mol — evita OOV no RL/sampling (ex. [S+])."""
    from reinvent.runmodes import create_adapter
    from reinvent.utils import get_tokens_from_vocabulary

    adapter, _, _ = create_adapter(str(prior), "inference", "cpu")
    return get_tokens_from_vocabulary(adapter.vocabulary)


def _filter_vocab_ok(smiles: list[str], allowed_tokens) -> tuple[list[str], int]:
    from reinvent.utils.config_parse import find_invalid_tokens

    kept: list[str] = []
    dropped = 0
    tok0 = allowed_tokens[0]
    for smi in smiles:
        bad = find_invalid_tokens(smi, tok0)
        if allowed_tokens[1]:
            bad |= find_invalid_tokens(smi, allowed_tokens[1])
        if bad:
            dropped += 1
            continue
        kept.append(smi)
    return kept, dropped


def main() -> None:
    ap = argparse.ArgumentParser()
    add_run_id_arg(ap)
    ap.add_argument("--dataset", type=str, default=None)
    ap.add_argument("--fold", type=int, default=None)
    ap.add_argument("--trn", type=Path, default=None)
    ap.add_argument("--tst", type=Path, default=None)
    ap.add_argument(
        "--n-seeds",
        type=int,
        default=16,
        help="Quantas moléculas do TRN viram seeds Mol2Mol RL (anti-OOM)",
    )
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument(
        "--prior",
        type=Path,
        default=DEFAULT_PRIOR,
        help="Prior para filtrar tokens OOV (default: mol2mol_medium_similarity)",
    )
    ap.add_argument(
        "--no-vocab-filter",
        action="store_true",
        help="Não filtrar SMILES fora do vocabulário do prior",
    )
    args = ap.parse_args()

    run_id = args.run_id
    trn_csv: Path | None = args.trn
    tst_csv: Path | None = args.tst

    if args.dataset is not None or args.fold is not None:
        if args.dataset is None or args.fold is None:
            raise SystemExit("Use --dataset e --fold juntos")
        # Se run_id ainda é o default e usuário passou dataset/fold, alinhar
        if run_id == "dopamine_fold1" and args.dataset.lower() == "dopamine" and args.fold == 1:
            pass
        elif run_id == "dopamine_fold1":
            run_id = make_run_id(args.dataset, args.fold)
        if trn_csv is None or tst_csv is None:
            t1, t2 = resolve_split_csvs(args.dataset, args.fold)
            trn_csv = trn_csv or t1
            tst_csv = tst_csv or t2
    elif trn_csv is None or tst_csv is None:
        try:
            ds, fold = parse_run_id(run_id)
            t1, t2 = resolve_split_csvs(ds, fold)
            trn_csv = trn_csv or t1
            tst_csv = tst_csv or t2
        except ValueError as e:
            raise SystemExit(
                f"{e}\nPara run_id custom (ex. smoke), passe --trn/--tst ou --dataset/--fold."
            ) from e

    assert trn_csv is not None and tst_csv is not None
    rp = get_run_paths(run_id)
    trn = _read_smiles(trn_csv)
    tst = _read_smiles(tst_csv)
    print(f"run_id={run_id}")
    print(f"TRN: {len(trn)} from {trn_csv}")
    print(f"TST: {len(tst)} from {tst_csv}")

    n_trn_oov = n_tst_oov = 0
    if not args.no_vocab_filter:
        if not args.prior.is_file():
            raise SystemExit(f"Prior para filtro de vocab não encontrado: {args.prior}")
        print(f"Filtrando OOV com prior={args.prior}")
        allowed = _load_allowed_tokens(args.prior)
        trn, n_trn_oov = _filter_vocab_ok(trn, allowed)
        tst, n_tst_oov = _filter_vocab_ok(tst, allowed)
        print(f"Após vocab: TRN={len(trn)} (drop {n_trn_oov}) TST={len(tst)} (drop {n_tst_oov})")

    RAW_DIR.mkdir(parents=True, exist_ok=True)
    _write_smi(rp.trn_smi, trn)
    _write_smi(rp.tst_smi, tst)

    rng = random.Random(args.seed)
    order = list(range(len(trn)))
    rng.shuffle(order)
    n = min(args.n_seeds, len(trn))
    if n < args.n_seeds:
        print(f"AVISO: pediu {args.n_seeds} seeds, só há {n} no TRN pós-filtro")
    seeds = [trn[i] for i in order[:n]]
    _write_smi(rp.trn_seeds_smi, seeds)

    rp.prepare_meta.write_text(
        f"run_id={run_id}\ntrn_src={trn_csv}\ntst_src={tst_csv}\n"
        f"n_trn={len(trn)}\nn_tst={len(tst)}\nn_seeds={n}\nseed={args.seed}\n"
        f"prior_vocab_filter={not args.no_vocab_filter}\n"
        f"n_trn_oov_dropped={n_trn_oov}\nn_tst_oov_dropped={n_tst_oov}\n"
        f"prior={args.prior}\n",
        encoding="utf-8",
    )
    print(f"Wrote {rp.trn_smi}")
    print(f"Wrote {rp.tst_smi}")
    print(f"Wrote {rp.trn_seeds_smi} ({n} seeds)")


if __name__ == "__main__":
    main()
