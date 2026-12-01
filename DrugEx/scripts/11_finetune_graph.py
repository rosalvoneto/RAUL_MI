#!/usr/bin/env python
"""Fine-tune Graph Transformer Papyrus no TRN (GPU se disponível)."""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")

import torch

torch.set_num_threads(2)

_DRUGEX = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_DRUGEX))

from drugex.data.corpus.vocabulary import VocGraph
from drugex.data.datasets import GraphFragDataSet
from drugex.training.generators import GraphTransformer
from drugex.training.monitors import FileMonitor

from src.config import add_config_arg, pick, resolve_config
from src.device_utils import device_label, resolve_gpus
from src.paths import (
    GRAPH_PRETRAINED_PKG,
    GRAPH_PRETRAINED_VOCAB,
    MODELS_DIR,
    add_run_id_arg,
    get_run_paths,
)


def main() -> None:
    ap = argparse.ArgumentParser()
    add_run_id_arg(ap)
    add_config_arg(ap)
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--batch-size", type=int, default=None)
    ap.add_argument("--patience", type=int, default=None)
    args = ap.parse_args()

    cfg = resolve_config(args)
    epochs = pick(args.epochs, cfg, "graph", "finetune", "epochs", default=20)
    batch_size = pick(args.batch_size, cfg, "graph", "finetune", "batch_size", default=16)
    patience = pick(args.patience, cfg, "graph", "finetune", "patience", default=8)

    rp = get_run_paths(args.run_id)
    if not GRAPH_PRETRAINED_PKG.is_file():
        raise SystemExit("Rode scripts/01b_download_pretrained_graph.py")

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    gpus = resolve_gpus(True)
    print(
        f"run_id={args.run_id}  config={cfg['_config_path']}  "
        f"device={device_label()} gpus={gpus}  FT epochs={epochs}"
    )

    voc = VocGraph.fromFile(str(GRAPH_PRETRAINED_VOCAB))
    ds_train = GraphFragDataSet(str(rp.graph_train))
    ds_train.setVoc(voc)
    ds_test = GraphFragDataSet(str(rp.graph_test))
    ds_test.setVoc(voc)

    train_loader = ds_train.asDataLoader(batch_size=batch_size)
    valid_loader = ds_test.asDataLoader(batch_size=batch_size)

    agent = GraphTransformer(voc_trg=voc, use_gpus=gpus)
    agent.loadStatesFromFile(str(GRAPH_PRETRAINED_PKG))

    monitor = FileMonitor(
        str(rp.graph_ft_prefix),
        save_smiles=True,
        save_model_option="best",
        reset_directory=True,
    )

    t0 = time.time()
    agent.fit(
        train_loader,
        valid_loader,
        epochs=epochs,
        patience=patience,
        monitor=monitor,
    )
    elapsed = time.time() - t0
    meta = {
        "mode": "finetune_graph",
        "run_id": args.run_id,
        "config": cfg["_config_path"],
        "pretrained": str(GRAPH_PRETRAINED_PKG),
        "epochs": epochs,
        "batch_size": batch_size,
        "patience": patience,
        "device": device_label(),
        "wall_seconds": elapsed,
        "model_prefix": str(rp.graph_ft_prefix),
    }
    Path(str(rp.graph_ft_prefix) + "_run_meta.json").write_text(
        json.dumps(meta, indent=2), encoding="utf-8"
    )
    print(f"Graph FT done in {elapsed/60:.1f} min → {rp.graph_ft_prefix}.pkg")


if __name__ == "__main__":
    main()
