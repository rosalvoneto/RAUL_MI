#!/usr/bin/env python
"""Baixa Graph Transformer Papyrus 05.5 (Zenodo 7085421) → DrugEx/pretrained/graph/."""

from __future__ import annotations

import argparse
import hashlib
import sys
import zipfile
from pathlib import Path
from urllib.request import urlretrieve

_DRUGEX = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_DRUGEX))

from src.paths import GRAPH_PRETRAINED_DIR, GRAPH_PRETRAINED_PKG, GRAPH_PRETRAINED_VOCAB

ZENODO_URL = (
    "https://zenodo.org/api/records/7085421/files/DrugEx_PT_Papyrus05.5.zip/content"
)
ZIP_NAME = "DrugEx_PT_Papyrus05.5_graph.zip"
EXPECTED_MD5 = "c8d1c3b57ccd84b8c30bb166dc461b14"


def _md5(path: Path) -> str:
    h = hashlib.md5()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    GRAPH_PRETRAINED_DIR.mkdir(parents=True, exist_ok=True)
    if GRAPH_PRETRAINED_PKG.is_file() and GRAPH_PRETRAINED_VOCAB.is_file() and not args.force:
        print(f"Já existe: {GRAPH_PRETRAINED_PKG}")
        return

    zip_path = GRAPH_PRETRAINED_DIR.parent / ZIP_NAME
    print(f"Baixando {ZENODO_URL} ...")
    urlretrieve(ZENODO_URL, zip_path)
    md5 = _md5(zip_path)
    print(f"MD5={md5}")
    if md5 != EXPECTED_MD5:
        print(f"AVISO: MD5 esperado {EXPECTED_MD5}, obtido {md5}")

    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(GRAPH_PRETRAINED_DIR)
    assert GRAPH_PRETRAINED_PKG.is_file(), GRAPH_PRETRAINED_PKG
    assert GRAPH_PRETRAINED_VOCAB.is_file(), GRAPH_PRETRAINED_VOCAB
    print("OK:", GRAPH_PRETRAINED_PKG)


if __name__ == "__main__":
    main()
