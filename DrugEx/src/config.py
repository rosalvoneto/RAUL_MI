"""Carrega DrugEx/config.yaml e helpers para defaults de argparse."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import yaml

from src.paths import DRUGEX_ROOT

DEFAULT_CONFIG_PATH = DRUGEX_ROOT / "config.yaml"


def default_config_path() -> Path:
    env = os.environ.get("DRUGEX_CONFIG")
    if env:
        return Path(env)
    return DEFAULT_CONFIG_PATH


def load_config(path: Path | str | None = None) -> dict[str, Any]:
    cfg_path = Path(path) if path is not None else default_config_path()
    if not cfg_path.is_file():
        raise FileNotFoundError(f"Config não encontrado: {cfg_path}")
    with cfg_path.open(encoding="utf-8") as fh:
        data = yaml.safe_load(fh) or {}
    if not isinstance(data, dict):
        raise ValueError(f"Config inválido (espere mapping): {cfg_path}")
    data["_config_path"] = str(cfg_path.resolve())
    return data


def cfg_get(cfg: dict[str, Any], *keys: str, default: Any = None) -> Any:
    cur: Any = cfg
    for k in keys:
        if not isinstance(cur, dict) or k not in cur:
            return default
        cur = cur[k]
    return cur


def add_config_arg(parser) -> None:
    parser.add_argument(
        "--config",
        type=Path,
        default=None,
        help=f"YAML de hiperparâmetros (default: {DEFAULT_CONFIG_PATH} ou $DRUGEX_CONFIG)",
    )


def resolve_config(args) -> dict[str, Any]:
    """Carrega config a partir de args.config (pode ser None)."""
    path = getattr(args, "config", None) or default_config_path()
    return load_config(path)


def pick(cli_val: Any, cfg: dict[str, Any], *keys: str, default: Any = None) -> Any:
    """CLI explícito ganha; senão valor do YAML; senão default."""
    if cli_val is not None:
        return cli_val
    return cfg_get(cfg, *keys, default=default)
