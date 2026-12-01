#!/usr/bin/env python
"""Copia/normaliza CSVs TRN/TST para o layout DrugEx (somente leitura da origem)."""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

_DRUGEX = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_DRUGEX))

from src.paths import (
    DEFAULT_TRN_CSV,
    DEFAULT_TST_CSV,
    RAW_DIR,
    add_run_id_arg,
    get_run_paths,
    make_run_id,
    parse_run_id,
    resolve_split_csvs,
)


def _read_smiles(csv_path: Path) -> list[str]:
    rows: list[str] = []
    with csv_path.open(newline="", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        if not reader.fieldnames or "SMILES" not in reader.fieldnames:
            fh.seek(0)
            plain = csv.reader(fh)
            next(plain, None)
            for r in plain:
                if r and r[0].strip() and r[0].strip().upper() != "SMILES":
                    rows.append(r[0].strip())
            return rows
        for r in reader:
            smi = (r.get("SMILES") or "").strip()
            if smi:
                rows.append(smi)
    return rows


def _write_tsv(path: Path, smiles: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh, delimiter="\t")
        w.writerow(["SMILES"])
        for s in smiles:
            w.writerow([s])


def main() -> None:
    ap = argparse.ArgumentParser()
    add_run_id_arg(ap)
    ap.add_argument("--dataset", type=str, default=None, help="dopamine|zinc (com --fold)")
    ap.add_argument("--fold", type=int, default=None, help="1..5 (com --dataset)")
    ap.add_argument("--trn", type=Path, default=None)
    ap.add_argument("--tst", type=Path, default=None)
    args = ap.parse_args()

    if args.dataset is not None or args.fold is not None:
        if args.dataset is None or args.fold is None:
            raise SystemExit("Use --dataset e --fold juntos")
        run_id = make_run_id(args.dataset, args.fold)
        trn_csv, tst_csv = resolve_split_csvs(args.dataset, args.fold)
    else:
        run_id = args.run_id
        try:
            ds, fold = parse_run_id(run_id)
            trn_csv, tst_csv = resolve_split_csvs(ds, fold)
        except ValueError:
            trn_csv, tst_csv = DEFAULT_TRN_CSV, DEFAULT_TST_CSV

    if args.trn is not None:
        trn_csv = args.trn
    if args.tst is not None:
        tst_csv = args.tst

    rp = get_run_paths(run_id)
    trn = _read_smiles(trn_csv)
    tst = _read_smiles(tst_csv)
    print(f"run_id={run_id}")
    print(f"TRN: {len(trn)} from {trn_csv}")
    print(f"TST: {len(tst)} from {tst_csv}")

    RAW_DIR.mkdir(parents=True, exist_ok=True)
    _write_tsv(rp.trn_tsv, trn)
    _write_tsv(rp.tst_tsv, tst)
    _write_tsv(rp.trn_for_drugex, trn)

    rp.prepare_meta.write_text(
        f"run_id={run_id}\ntrn_src={trn_csv}\ntst_src={tst_csv}\n"
        f"n_trn={len(trn)}\nn_tst={len(tst)}\n",
        encoding="utf-8",
    )
    print(f"Wrote {rp.trn_tsv}")
    print(f"Wrote {rp.tst_tsv}")


if __name__ == "__main__":
    main()
