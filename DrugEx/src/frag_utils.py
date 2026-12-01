"""Utilitários de fragmento/scaffold usando RDKit + API DrugEx Fragmenter (stock)."""

from __future__ import annotations

from rdkit import Chem
from rdkit.Chem.Scaffolds import MurckoScaffold

try:
    from drugex.molecules.converters.fragmenters import Fragmenter
except Exception:  # pragma: no cover
    Fragmenter = None


def murcko_scaffold(smiles: str) -> str | None:
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    try:
        scaf = MurckoScaffold.GetScaffoldForMol(mol)
        if scaf is None or scaf.GetNumAtoms() == 0:
            return None
        return Chem.MolToSmiles(scaf)
    except Exception:
        return None


def largest_brics_fragment(smiles: str, n_frags: int = 4) -> str | None:
    """Maior fragmento BRICS do lead (API DrugEx Fragmenter), fallback Murcko/lead."""
    if Fragmenter is not None:
        try:
            fragmenter = Fragmenter(n_frags, n_frags, "brics")
            pairs = fragmenter(smiles)
            # pairs: list of (frag_smiles, mol_smiles) or similar
            frags: list[str] = []
            if pairs is None:
                pairs = []
            for item in pairs:
                if isinstance(item, (list, tuple)) and item:
                    frags.append(str(item[0]))
                elif isinstance(item, str):
                    frags.append(item)
            best = None
            best_n = -1
            for f in frags:
                m = Chem.MolFromSmiles(f)
                if m is None:
                    continue
                n = m.GetNumHeavyAtoms()
                if n > best_n:
                    best_n = n
                    best = Chem.MolToSmiles(m)
            if best is not None:
                return best
        except Exception:
            pass
    scaf = murcko_scaffold(smiles)
    if scaf is not None:
        return scaf
    mol = Chem.MolFromSmiles(smiles)
    return Chem.MolToSmiles(mol) if mol is not None else None


def conditioning_fragment(smiles: str, mode: str = "murcko") -> str | None:
    """
    mode:
      - murcko: scaffold Murcko (default; estável para scaffold-based)
      - brics: maior fragmento BRICS (DrugEx Fragmenter)
      - lead: molécula inteira como 'fragmento' (dummyMolsFromFragments)
    """
    if mode == "lead":
        mol = Chem.MolFromSmiles(smiles)
        return Chem.MolToSmiles(mol) if mol is not None else None
    if mode == "brics":
        return largest_brics_fragment(smiles)
    return murcko_scaffold(smiles) or largest_brics_fragment(smiles)
