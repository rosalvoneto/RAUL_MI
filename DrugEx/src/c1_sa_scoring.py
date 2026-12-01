"""Scoring C1+SA alinhado ao poc4 RAUL (lógica copiada/reimplementada aqui).

Sucesso:
  LogP ∈ [2, 3]  ∧  QED ≥ 0.75  ∧  Tanimoto(lead) ≥ 0.70  ∧  SA ≤ 4.0

Tanimoto: Morgan radius=2, nBits=2048 (igual ao protocolo poc4).
SA: usa o scorer embutido do DrugEx (Ertl SA Score), mesma família do RDKit Contrib.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from typing import Any

import numpy as np
from rdkit import Chem, DataStructs
from rdkit.Chem import Crippen, QED, AllChem

try:
    from drugex.training.scorers.sascorer import calculateScore as drugex_sa
except Exception:  # pragma: no cover
    drugex_sa = None

LOGP_MIN = 2.0
LOGP_MAX = 3.0
QED_THRESHOLD = 0.75
TANIMOTO_THRESHOLD = 0.70
SA_MAX = 4.0
MORGAN_RADIUS = 2
MORGAN_NBITS = 2048


def canonical_smiles(smiles: str) -> str | None:
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    return Chem.MolToSmiles(mol)


def mol_logp_qed(smiles: str) -> tuple[float | None, float | None]:
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None, None
    try:
        return float(Crippen.MolLogP(mol)), float(QED.qed(mol))
    except Exception:
        return None, None


@lru_cache(maxsize=200_000)
def calculate_sa(smiles: str) -> float | None:
    mol = Chem.MolFromSmiles(smiles)
    if mol is None or drugex_sa is None:
        return None
    try:
        return float(drugex_sa(mol))
    except Exception:
        return None


def morgan_fp(smiles: str):
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    try:
        return AllChem.GetMorganFingerprintAsBitVect(
            mol, MORGAN_RADIUS, nBits=MORGAN_NBITS
        )
    except Exception:
        return None


def tanimoto(smiles: str, lead_fp) -> float | None:
    fp = morgan_fp(smiles)
    if fp is None or lead_fp is None:
        return None
    return float(DataStructs.TanimotoSimilarity(fp, lead_fp))


def binary_success_c1_sa(
    logp: float | None,
    qed: float | None,
    tan: float | None,
    sa: float | None,
    *,
    logp_min: float = LOGP_MIN,
    logp_max: float = LOGP_MAX,
    qed_threshold: float = QED_THRESHOLD,
    tanimoto_threshold: float = TANIMOTO_THRESHOLD,
    sa_max: float = SA_MAX,
) -> bool:
    if None in (logp, qed, tan, sa):
        return False
    return (
        logp_min <= logp <= logp_max
        and qed >= qed_threshold
        and tan >= tanimoto_threshold
        and sa <= sa_max
    )


@dataclass
class MoleculeScore:
    smiles: str
    logp: float | None
    qed: float | None
    tanimoto: float | None
    sa: float | None
    success: bool

    @property
    def logp_ok(self) -> bool:
        return self.logp is not None and LOGP_MIN <= self.logp <= LOGP_MAX

    @property
    def qed_ok(self) -> bool:
        return self.qed is not None and self.qed >= QED_THRESHOLD

    @property
    def tan_ok(self) -> bool:
        return self.tanimoto is not None and self.tanimoto >= TANIMOTO_THRESHOLD

    @property
    def sa_ok(self) -> bool:
        return self.sa is not None and self.sa <= SA_MAX


def score_vs_lead(smiles: str, lead_smiles: str) -> MoleculeScore:
    lead_fp = morgan_fp(lead_smiles)
    logp, qed = mol_logp_qed(smiles)
    tan = tanimoto(smiles, lead_fp)
    sa = calculate_sa(smiles)
    ok = binary_success_c1_sa(logp, qed, tan, sa)
    return MoleculeScore(smiles, logp, qed, tan, sa, ok)


def joint_desirability(score: MoleculeScore) -> float:
    """Proxy contínuo [0,1] para ranking (produto de saturações)."""
    if score.logp is None or score.qed is None or score.tanimoto is None or score.sa is None:
        return 0.0
    # LogP: 1 dentro da banda, decai linearmente fora (m=1)
    if LOGP_MIN <= score.logp <= LOGP_MAX:
        f_logp = 1.0
    else:
        dist = min(abs(score.logp - LOGP_MIN), abs(score.logp - LOGP_MAX))
        f_logp = max(0.0, 1.0 - dist)
    f_qed = min(score.qed / QED_THRESHOLD, 1.0)
    f_tan = min(score.tanimoto / TANIMOTO_THRESHOLD, 1.0)
    if score.sa <= SA_MAX:
        f_sa = 1.0
    else:
        f_sa = max(0.0, 1.0 - (score.sa - SA_MAX) / 2.0)
    return float(f_logp * f_qed * f_tan * f_sa)


def summarize_rates(rows: list[dict[str, Any]]) -> dict[str, float]:
    n = len(rows)
    if n == 0:
        return {}
    return {
        "n": float(n),
        "success_rate": float(np.mean([r["success"] for r in rows])),
        "logp_ok_rate": float(np.mean([r["logp_ok"] for r in rows])),
        "qed_ok_rate": float(np.mean([r["qed_ok"] for r in rows])),
        "tan_ok_rate": float(np.mean([r["tan_ok"] for r in rows])),
        "sa_ok_rate": float(np.mean([r["sa_ok"] for r in rows])),
    }
