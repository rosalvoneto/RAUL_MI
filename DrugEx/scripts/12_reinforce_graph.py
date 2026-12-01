#!/usr/bin/env python
"""RL Graph Transformer com ambiente C1 props (LogP/QED/SA) — API FragGraphExplorer."""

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
from drugex.training.explorers import FragGraphExplorer
from drugex.training.generators import GraphTransformer
from drugex.training.monitors import FileMonitor

from src.config import add_config_arg, pick, resolve_config
from src.device_utils import device_label, resolve_gpus
from src.environment_c1_sa import build_c1_sa_environment, env_kwargs_from_cfg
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
    ap.add_argument("--min-epochs", type=int, default=None)
    ap.add_argument("--patience", type=int, default=None)
    ap.add_argument("--batch-size", type=int, default=None)
    ap.add_argument("--n-samples", type=int, default=None)
    ap.add_argument("--epsilon", type=float, default=None)
    args = ap.parse_args()

    cfg = resolve_config(args)
    epochs = pick(args.epochs, cfg, "graph", "reinforce", "epochs", default=30)
    min_epochs = pick(args.min_epochs, cfg, "graph", "reinforce", "min_epochs", default=5)
    patience = pick(args.patience, cfg, "graph", "reinforce", "patience", default=12)
    batch_size = pick(args.batch_size, cfg, "graph", "reinforce", "batch_size", default=16)
    n_samples = pick(args.n_samples, cfg, "graph", "reinforce", "n_samples", default=128)
    epsilon = pick(args.epsilon, cfg, "graph", "reinforce", "epsilon", default=0.1)

    rp = get_run_paths(args.run_id)
    ft_pkg = Path(str(rp.graph_ft_prefix) + ".pkg")
    if not ft_pkg.is_file():
        raise SystemExit(f"Rode 11_finetune_graph.py --run-id {args.run_id}. Falta {ft_pkg}")

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    gpus = resolve_gpus(True)
    print(
        f"run_id={args.run_id}  config={cfg['_config_path']}  "
        f"device={device_label()} gpus={gpus}  RL epochs={epochs}  "
        f"min_epochs={min_epochs} patience={patience} n_samples={n_samples}"
    )

    voc = VocGraph.fromFile(str(GRAPH_PRETRAINED_VOCAB))
    ds_train = GraphFragDataSet(str(rp.graph_train))
    ds_train.setVoc(voc)
    ds_test = GraphFragDataSet(str(rp.graph_test))
    ds_test.setVoc(voc)

    # n_samples<=0: usa todos os pares (default DrugEx). Evita desired_ratio em ~25 mols.
    if n_samples is not None and n_samples > 0:
        train_loader = ds_train.asDataLoader(
            batch_size=batch_size, n_samples=n_samples
        )
        valid_loader = ds_test.asDataLoader(
            batch_size=batch_size, n_samples=max(64, n_samples // 2)
        )
    else:
        train_loader = ds_train.asDataLoader(batch_size=batch_size)
        valid_loader = ds_test.asDataLoader(batch_size=batch_size)

    agent = GraphTransformer(voc_trg=voc, use_gpus=gpus)
    agent.loadStatesFromFile(str(ft_pkg))
    prior = GraphTransformer(voc_trg=voc, use_gpus=gpus)
    prior.loadStatesFromFile(str(GRAPH_PRETRAINED_PKG))

    env_kw = env_kwargs_from_cfg(cfg, "graph")
    env = build_c1_sa_environment(**env_kw)
    explorer = FragGraphExplorer(
        agent=agent,
        env=env,
        mutate=prior,
        epsilon=epsilon,
        batch_size=batch_size,
        n_samples=n_samples,
        use_gpus=gpus,
    )

    monitor = FileMonitor(
        str(rp.graph_rl_prefix),
        save_smiles=True,
        save_model_option="best",
        reset_directory=True,
    )

    t0 = time.time()
    explorer.fit(
        train_loader,
        valid_loader,
        monitor=monitor,
        epochs=epochs,
        patience=patience,
        criteria="desired_ratio",
        min_epochs=min_epochs,
    )
    elapsed = time.time() - t0
    meta = {
        "mode": "reinforce_graph",
        "run_id": args.run_id,
        "config": cfg["_config_path"],
        "agent_init": str(ft_pkg),
        "prior": str(GRAPH_PRETRAINED_PKG),
        "objectives": ["logP∈[2,3]", "QED≥0.75", "SA≤4"],
        "note": "Similaridade via condicionamento a fragmento na eval (não Tan no RL)",
        "epochs": epochs,
        "min_epochs": min_epochs,
        "patience": patience,
        "batch_size": batch_size,
        "n_samples": n_samples,
        "epsilon": epsilon,
        "logp_sigma": env_kw["logp_sigma"],
        "qed_lower_x": env_kw["qed_lower_x"],
        "desired_thresholds": env_kw["desired_thresholds"],
        "device": device_label(),
        "wall_seconds": elapsed,
        "model_prefix": str(rp.graph_rl_prefix),
    }
    Path(str(rp.graph_rl_prefix) + "_run_meta.json").write_text(
        json.dumps(meta, indent=2), encoding="utf-8"
    )
    print(f"Graph RL done in {elapsed/60:.1f} min → {rp.graph_rl_prefix}.pkg")


if __name__ == "__main__":
    main()
