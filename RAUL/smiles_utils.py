"""Local SMILES / fingerprint helpers (standalone; no imports outside RAUL/)."""

from __future__ import annotations

import pandas as pd
from rdkit import Chem, DataStructs
from rdkit.Chem import AllChem, Crippen, QED

try:
    from rdkit.Chem import rdFingerprintGenerator

    _use_morgan_generator = True
    _morgan_gen_cache: dict[tuple[int, int], object] = {}
except ImportError:
    _use_morgan_generator = False
    _morgan_gen_cache = {}


def canonical_smiles(smiles: str) -> str | None:
    """Canonical SMILES; None if invalid."""
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    return Chem.MolToSmiles(mol, canonical=True)


def mol_logp_qed(smiles: str) -> tuple[float | None, float | None]:
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None, None
    try:
        logp = float(Crippen.MolLogP(mol))
        qed = float(QED.qed(mol))
    except Exception:
        return None, None
    return logp, qed


def get_morgan_fingerprint(smiles: str, radius: int = 2, n_bits: int = 2048):
    """Morgan fingerprint (MorganGenerator when available; else GetMorganFingerprintAsBitVect)."""
    try:
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            return None
        if _use_morgan_generator:
            try:
                key = (radius, n_bits)
                if key not in _morgan_gen_cache:
                    _morgan_gen_cache[key] = rdFingerprintGenerator.GetMorganGenerator(
                        radius=radius, fpSize=n_bits, useCountSimulation=False
                    )
                fp = _morgan_gen_cache[key].GetFingerprint(mol)
                if fp is not None:
                    return fp
            except Exception:
                pass
        return AllChem.GetMorganFingerprintAsBitVect(mol, radius, nBits=n_bits)
    except Exception:
        return None


def calculate_tanimoto_similarity(fp1, fp2) -> float:
    if fp1 is None or fp2 is None:
        return 0.0
    return float(DataStructs.TanimotoSimilarity(fp1, fp2))


def tanimoto_to_lead(smiles: str, lead_fp) -> float | None:
    fp = get_morgan_fingerprint(smiles)
    if fp is None or lead_fp is None:
        return None
    return float(calculate_tanimoto_similarity(fp, lead_fp))


def getSmilesFromFile(file_path: str) -> list[str]:
    """Read SMILES from the last column of a CSV."""
    try:
        df = pd.read_csv(file_path)
        smiles_column = df.columns[-1]
        smiles_list = df[smiles_column].tolist()
        return [str(s).strip() for s in smiles_list if pd.notna(s) and str(s).strip()]
    except FileNotFoundError:
        raise FileNotFoundError(f"Arquivo não encontrado: {file_path}") from None
    except Exception as e:
        raise ValueError(f"Erro ao processar arquivo: {e}") from e
