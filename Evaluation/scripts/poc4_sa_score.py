"""
poc4_sa_score.py — Wrapper fino do SA Score (Ertl & Schuffenhauer) via
rdkit.Contrib.SA_Score (já presente no venv). Não modifica o fluxo principal.

Uso: sa = calculate_sa(smiles)  # float in [1, 10], None se inválido
"""

from __future__ import annotations

import sys
from functools import lru_cache
from pathlib import Path

from rdkit import Chem

_REPO_ROOT = Path(__file__).resolve().parent.parent
_SA_DIR = (
    _REPO_ROOT
    / "venv"
    / "lib"
    / "python3.12"
    / "site-packages"
    / "rdkit"
    / "Contrib"
    / "SA_Score"
)


def _ensure_sascorer():
    if str(_SA_DIR) not in sys.path:
        if not _SA_DIR.is_dir():
            raise ImportError(
                f"rdkit Contrib SA_Score não encontrado em {_SA_DIR}. "
                "Instale rdkit com Contrib/SA_Score."
            )
        sys.path.insert(0, str(_SA_DIR))
    import sascorer  # type: ignore

    return sascorer


@lru_cache(maxsize=200_000)
def calculate_sa(smiles: str) -> float | None:
    """SA Score RDKit Contrib; menor = mais fácil de sintetizar. Faixa típica [1, 10]."""
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    try:
        sascorer = _ensure_sascorer()
        return float(sascorer.calculateScore(mol))
    except Exception:
        return None
