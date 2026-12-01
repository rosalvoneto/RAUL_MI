#!/usr/bin/env python
"""Preprocessa TRN para Graph Transformer (BRICS fragment pairs) — API stock."""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")

_DRUGEX = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_DRUGEX))

from drugex.data.corpus.vocabulary import VocGraph
from drugex.data.datasets import GraphFragDataSet
from drugex.data.fragments import (
    FragmentCorpusEncoder,
    FragmentPairsSplitter,
    GraphFragmentEncoder,
)
from drugex.data.processing import Standardization
from drugex.molecules.converters.fragmenters import Fragmenter
from drugex.molecules.converters.standardizers import DefaultStandardizer

from src.config import add_config_arg, pick, resolve_config
from src.paths import add_run_id_arg, get_run_paths


def main() -> None:
    ap = argparse.ArgumentParser()
    add_run_id_arg(ap)
    add_config_arg(ap)
    ap.add_argument("--input", type=Path, default=None)
    ap.add_argument("--n-proc", type=int, default=None)
    ap.add_argument("--n-frags", type=int, default=None)
    ap.add_argument("--test-split", type=float, default=None)
    args = ap.parse_args()

    cfg = resolve_config(args)
    n_proc = pick(args.n_proc, cfg, "n_proc", default=1)
    n_frags = pick(args.n_frags, cfg, "graph", "preprocess", "n_frags", default=4)
    test_split = pick(args.test_split, cfg, "graph", "preprocess", "test_split", default=0.1)

    rp = get_run_paths(args.run_id)
    inp = args.input or rp.trn_for_drugex
    if not inp.is_file():
        raise SystemExit(f"Rode scripts/00_prepare_data.py --run-id {args.run_id}. Falta {inp}")

    rp.graph_encoded_dir.mkdir(parents=True, exist_ok=True)
    import pandas as pd

    df = pd.read_csv(inp, sep="\t")
    col = "SMILES" if "SMILES" in df.columns else df.columns[0]
    smiles_raw = [str(x) for x in df[col].tolist() if str(x).strip()]

    standardizer = Standardization(
        standardizer=DefaultStandardizer(), n_proc=n_proc, chunk_size=64
    )
    smiles = [s for s in standardizer.apply(smiles_raw) if s]
    print(
        f"run_id={args.run_id}  config={cfg['_config_path']}  "
        f"Padronizadas: {len(smiles)} / {len(smiles_raw)}"
    )

    ds_train = GraphFragDataSet(str(rp.graph_train), rewrite=True)
    ds_test = GraphFragDataSet(str(rp.graph_test), rewrite=True)

    splitter = FragmentPairsSplitter(test_split, 1e4, seed=42)
    encoder = FragmentCorpusEncoder(
        fragmenter=Fragmenter(n_frags, n_frags, "brics"),
        encoder=GraphFragmentEncoder(VocGraph(n_frags=n_frags)),
        pairs_splitter=splitter,
        n_proc=n_proc,
        chunk_size=32,
    )
    encoder.apply(smiles, encodingCollectors=[ds_test, ds_train])

    n_tr = len(ds_train.getData())
    n_te = len(ds_test.getData())
    print(f"Encoded graph pairs: train={n_tr} test={n_te}")
    print(f"Wrote {rp.graph_train}, {rp.graph_test}")
    if n_tr == 0:
        raise SystemExit("Nenhum par fragmento–molécula no train.")


if __name__ == "__main__":
    main()
