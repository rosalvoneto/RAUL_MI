#!/usr/bin/env python
"""Roda staged_learning Mol2Mol via CLI `reinvent` (conda reinvent4)."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_ROOT))

from src.paths import MODELS_DIR, LOGS_DIR, add_run_id_arg, get_run_paths


def _find_reinvent() -> str:
    env = os.environ.get("REINVENT_BIN")
    if env and Path(env).is_file():
        return env
    which = shutil.which("reinvent")
    if which:
        return which
    # fallback conda env
    candidate = Path.home() / "miniforge3/envs/reinvent4/bin/reinvent"
    if candidate.is_file():
        return str(candidate)
    raise SystemExit(
        "CLI `reinvent` não encontrado. Ative: conda activate reinvent4"
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    add_run_id_arg(ap)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--toml", type=Path, default=None)
    args = ap.parse_args()

    rp = get_run_paths(args.run_id)
    toml = args.toml or rp.train_toml
    if not toml.is_file():
        raise SystemExit(f"Falta {toml} — rode scripts/01_write_configs.py")

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    LOGS_DIR.mkdir(parents=True, exist_ok=True)

    reinvent = _find_reinvent()
    cmd = [
        reinvent,
        "-s",
        str(args.seed),
        "-l",
        str(rp.train_log),
        str(toml),
    ]
    print("CMD:", " ".join(cmd))
    t0 = time.time()
    proc = subprocess.run(cmd, cwd=str(_ROOT))
    wall = time.time() - t0
    if proc.returncode != 0:
        raise SystemExit(f"reinvent falhou (exit={proc.returncode}); veja {rp.train_log}")

    peak = None
    if rp.train_log.is_file():
        for line in rp.train_log.read_text(encoding="utf-8", errors="replace").splitlines():
            if "Peak main memory usage:" in line:
                try:
                    peak = float(line.split("Peak main memory usage:")[-1].split()[0])
                except Exception:
                    pass

    meta = {
        "mode": "reinforce_mol2mol",
        "run_id": args.run_id,
        "toml": str(toml),
        "chkpt": str(rp.agent_chkpt),
        "seed": args.seed,
        "wall_seconds": wall,
        "peak_ram_mib": peak,
        "reinvent_bin": reinvent,
        "log": str(rp.train_log),
    }
    rp.run_meta.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(json.dumps(meta, indent=2))
    if not rp.agent_chkpt.is_file():
        raise SystemExit(f"Checkpoint esperado não encontrado: {rp.agent_chkpt}")


if __name__ == "__main__":
    main()
