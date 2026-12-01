#!/usr/bin/env python3
"""
Gera uma figura em qualidade de publicação, mostrando a trajetória de refinamento
molecular (grelha 2 colunas em serpente: linhas alternam → e ←, setas só ortogonais)
a partir de uma sequência cronológica de SMILES.

Características principais:
- Lê arquivos .txt, .smi ou .csv contendo uma sequência de SMILES.
- Valida os SMILES com RDKit e calcula automaticamente o LogP.
- Desenha cada molécula em 2D com RDKit.
- Entre etapas consecutivas, alinha a molécula B ao scaffold de A
  (GenerateDepictionMatching2DStructure) e destaca em B as diferenças
  usando correspondência de subestrutura direta (fallback: MCS restrito a anéis).
- Organiza duas moléculas por linha em serpente (zigzag), com setas horizontais e verticais.
- Exporta a figura final em PNG e TIFF a 300 DPI.

Exemplos de uso:
    python plot_molecule_refinement_trajectory.py \
        --input dataset/example_refinement_path.txt \
        --output report_images/refinement_trajectory

    python plot_molecule_refinement_trajectory.py \
        --input dados/trajectory.csv \
        --output figures/trajectory_fold5 \
        --smiles-column smiles

    python plot_molecule_refinement_trajectory.py \
        --input trajetoria.txt \
        --output report_images/com_rotulos \
        --label-reactions
"""

from __future__ import annotations

import argparse
import csv
import math
import sys
from dataclasses import dataclass
from functools import lru_cache
from io import BytesIO
from pathlib import Path
from typing import Iterable

_ROOT = Path(__file__).resolve().parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import matplotlib

matplotlib.use("Agg")

import matplotlib.image as mpimg
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import ConnectionPatch
from matplotlib.patches import FancyBboxPatch
from PIL import Image, ImageDraw
from rdkit import Chem
from rdkit import RDLogger
from rdkit.Chem import AllChem
from rdkit.Chem import Crippen
from rdkit.Chem import Descriptors
from rdkit.Chem import rdFMCS
from rdkit.Chem import rdDepictor
from rdkit.Chem.Draw import rdMolDraw2D


RDLogger.DisableLog("rdApp.*")

DEFAULT_COLUMN_WIDTH_CM = 8.5
CM_TO_INCH = 1.0 / 2.54
DEFAULT_DPI = 300

MIT_BLUE = "#005C8A"
PANEL_FACE = "#FAFAFA"
PANEL_EDGE = "#D8D8D8"
PANEL_SOURCE_FACE = "#FFF8E4"
PANEL_SOURCE_EDGE = "#E6D48A"
PANEL_TARGET_FACE = "#E8F5E9"
PANEL_TARGET_EDGE = "#A5D6A7"
TEXT_MUTED = "#4A4A4A"
TEXT_LOGP = "#1A1A1A"

HIGHLIGHT_ATOM_RGB = (0.92, 0.32, 0.22)
HIGHLIGHT_BOND_RGB = (0.85, 0.28, 0.18)


# ---------------------------------------------------------------------------
# Inferência de regras bioisostéricas (reutiliza lógica do ambiente)
# ---------------------------------------------------------------------------

def _load_reactions_bioisosterism() -> dict[str, str]:
    """Mesmo dicionário usado em `MolecularRefinementEnv` / `rdkit_descriptor_bounds`."""
    from Envs.rdkit_descriptor_bounds import REACTIONS_BIOISOSTERIC_LOGP

    return REACTIONS_BIOISOSTERIC_LOGP


@lru_cache(maxsize=32)
def _reaction_from_smarts(reaction_smarts: str):
    return AllChem.ReactionFromSmarts(reaction_smarts)


def _apply_single_site_reaction_mirror(
    smiles: str,
    reaction_smarts: str,
    min_size_ratio: float = 0.7,
    min_mw_ratio: float = 0.7,
) -> tuple[str, int]:
    """
    Espelha `apply_single_site_reaction` de `MolecularRefinementEnv` (mesmos filtros),
    sem depender do cache global do treino — para inferir qual regra leva A→B.
    """
    try:
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            return smiles, 1
        original_heavy = mol.GetNumHeavyAtoms()
        original_mw = Descriptors.MolWt(mol)
        if original_heavy == 0 or original_mw == 0:
            return smiles, 2

        rxn = _reaction_from_smarts(reaction_smarts)
        products = rxn.RunReactants((mol,))
        if not products:
            return smiles, 3

        for prod_tuple in products:
            for prod in prod_tuple:
                frags = Chem.GetMolFrags(prod, asMols=True, sanitizeFrags=False)
                if not frags:
                    continue
                main_frag = max(frags, key=lambda m: m.GetNumHeavyAtoms())
                product_heavy_unsanitized = main_frag.GetNumHeavyAtoms()
                if product_heavy_unsanitized / original_heavy < min_size_ratio:
                    continue
                try:
                    Chem.SanitizeMol(main_frag)
                except Exception:
                    continue
                product_smiles = Chem.MolToSmiles(main_frag, canonical=True)
                product_mol = Chem.MolFromSmiles(product_smiles)
                if product_mol is None:
                    continue
                product_heavy = product_mol.GetNumHeavyAtoms()
                if product_heavy / original_heavy < min_size_ratio:
                    continue
                product_mw = Descriptors.MolWt(product_mol)
                mw_ratio = product_mw / original_mw if original_mw > 0 else 1.0
                if mw_ratio < min_mw_ratio:
                    continue
                return product_smiles, 0
        return smiles, 4
    except Exception:
        return smiles, 5


def _canonical_smiles(smiles: str) -> str | None:
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    return Chem.MolToSmiles(mol, canonical=True)


def infer_bioisosterism_rule(
    smiles_a: str,
    smiles_b: str,
    reactions: dict[str, str] | None = None,
) -> str | None:
    """
    Identifica qual das 12 regras em `REACTIONS_BIOISOSTERIC_LOGP` transforma A em B,
    usando a mesma ordem de aplicação e filtros que o ambiente.

    Retorna o **nome da chave** do dicionário (ex.: ``replace_OH_with_F``) ou None se
    nenhuma regra reproduzir B a partir de A.
    """
    if reactions is None:
        reactions = _load_reactions_bioisosterism()
    canon_b = _canonical_smiles(smiles_b)
    if canon_b is None:
        return None
    for name, smarts in reactions.items():
        prod, err = _apply_single_site_reaction_mirror(smiles_a, smarts)
        if err != 0:
            continue
        canon_p = _canonical_smiles(prod)
        if canon_p == canon_b:
            return name.strip()
    return None


# ---------------------------------------------------------------------------
# Utilidades de posicionamento (coordenadas figura / label / seta)
# ---------------------------------------------------------------------------

def _axes_frac_to_fig_frac(ax, fig: plt.Figure, xf: float, yf: float) -> tuple[float, float]:
    disp = ax.transAxes.transform((xf, yf))
    return fig.transFigure.inverted().transform(disp)


def _clamp_fig_xy(lx: float, ly: float, margin: float = 0.02) -> tuple[float, float]:
    return (
        max(margin, min(1.0 - margin, lx)),
        max(margin, min(1.0 - margin, ly)),
    )


def _estimate_label_box_fig_size(
    fig: plt.Figure,
    label: str,
    fontsize: float,
) -> tuple[float, float]:
    """Estima largura/altura da caixa do rótulo em coordenadas da figura (0-1)."""
    fig_w_pts = fig.get_figwidth() * 72.0
    fig_h_pts = fig.get_figheight() * 72.0

    text_w_pts = max(12.0, fontsize * (0.64 * len(label) + 1.8))
    text_h_pts = max(8.0, fontsize * 1.9)

    return text_w_pts / fig_w_pts, text_h_pts / fig_h_pts


def _reaction_label_fig_coords(
    ax_a,
    ax_b,
    fig: plt.Figure,
    k: int,
    n: int,
    label: str,
    fontsize: float,
) -> tuple[float, float]:
    """
    Posição do rótulo da reação em coordenadas da figura (0–1).

    O texto é sempre horizontal (rotation=0). O deslocamento é sempre
    **perpendicular** ao traço da seta:

    - **Seta horizontal:** rótulo fica **abaixo** da seta (desloca em -y).
    - **Seta vertical:** rótulo fica **à direita** da seta (desloca em +x).
    """
    r1, c1 = _grid_cell_snake(k, n)
    r2, c2 = _grid_cell_snake(k + 1, n)
    pa = ax_a.get_position()
    pb = ax_b.get_position()
    label_w, label_h = _estimate_label_box_fig_size(fig, label, fontsize)
    gap = 0.008

    if r1 == r2:
        if c1 < c2:
            mx = (pa.x1 + pb.x0) / 2.0
        else:
            mx = (pa.x0 + pb.x1) / 2.0
        my = (pa.y0 + pa.y1 + pb.y0 + pb.y1) / 4.0
        lx = mx
        ly = my - (label_h / 2.0) - gap
        return _clamp_fig_xy(lx, ly)

    if r2 == r1 + 1 and c1 == c2:
        mx = (pa.x0 + pa.x1) / 2.0
        my = (pa.y0 + pb.y1) / 2.0
        lx = mx + (label_w / 2.0) + gap
        ly = my
        return _clamp_fig_xy(lx, ly)

    xy_a, xy_b = _connection_fractions_snake(k, k + 1, n)
    p1 = _axes_frac_to_fig_frac(ax_a, fig, xy_a[0], xy_a[1])
    p2 = _axes_frac_to_fig_frac(ax_b, fig, xy_b[0], xy_b[1])
    dx, dy = p2[0] - p1[0], p2[1] - p1[1]
    length = math.hypot(dx, dy) or 1e-9
    px, py = -dy / length, dx / length
    mx, my = (p1[0] + p2[0]) / 2.0, (p1[1] + p2[1]) / 2.0
    nudge = 0.026
    return _clamp_fig_xy(mx + nudge * px, my + nudge * py)


# ---------------------------------------------------------------------------
# Layout: rótulos dos painéis e grelha serpente
# ---------------------------------------------------------------------------

def _panel_label_and_style(i: int, n: int) -> tuple[str, str, str]:
    """
    Retorna (rótulo, cor de fundo do painel, cor da borda).

    - Primeira molécula: Source (fundo amarelo claro).
    - Intermediárias: Step 1, Step 2, … (fundo cinza neutro).
    - Última molécula: Target (fundo verde claro).
    """
    if n <= 1:
        return "Source", PANEL_SOURCE_FACE, PANEL_SOURCE_EDGE
    if i == 0:
        return "Source", PANEL_SOURCE_FACE, PANEL_SOURCE_EDGE
    if i == n - 1:
        return "Target", PANEL_TARGET_FACE, PANEL_TARGET_EDGE
    return f"Step {i}", PANEL_FACE, PANEL_EDGE


def _grid_cell_snake(i: int, n: int) -> tuple[int, int]:
    """
    Posição (linha, coluna) na grelha 2 colunas em padrão serpente (zigzag):

    - Linhas pares (0, 2, …): esquerda → direita.
    - Linhas ímpares (1, 3, …): direita → esquerda.
    """
    if n <= 1:
        return 0, 0
    if i == n - 1 and n % 2 == 1:
        r = (n - 1) // 2
        if r % 2 == 0:
            return (r, 0)
        return (r, 1)
    r = i // 2
    col = i % 2
    if r % 2 == 1:
        col = 1 - col
    return (r, col)


def _nrows_two_column(n: int) -> int:
    """Número de linhas na grelha 2×N."""
    if n <= 0:
        return 1
    return max(1, (n + 1) // 2)


def _connection_fractions_snake(
    i_from: int, i_to: int, n: int
) -> tuple[tuple[float, float], tuple[float, float]]:
    """
    Pontos (em fração do eixo) para ConnectionPatch entre moléculas consecutivas.
    Só ocorrem: seta horizontal ou seta vertical.
    """
    r1, c1 = _grid_cell_snake(i_from, n)
    r2, c2 = _grid_cell_snake(i_to, n)

    y_mid = 0.52

    if r1 == r2:
        if c1 == 0 and c2 == 1:
            return (1.0, y_mid), (0.0, y_mid)
        if c1 == 1 and c2 == 0:
            return (0.0, y_mid), (1.0, y_mid)
    if r2 == r1 + 1 and c1 == c2:
        return (0.5, 0.0), (0.5, 1.0)

    return (0.5, 0.0), (0.5, 1.0)


# ---------------------------------------------------------------------------
# Destaque de diferenças (substruct → MCS fallback) + alinhamento 2D
# ---------------------------------------------------------------------------

def _all_atoms_and_bonds(mol: Chem.Mol) -> tuple[list[int], list[int]]:
    ha = list(range(mol.GetNumAtoms()))
    hb = [b.GetIdx() for b in mol.GetBonds()]
    return ha, hb


def _find_common_via_substruct(
    mol_a: Chem.Mol, mol_b: Chem.Mol
) -> set[int] | None:
    """
    Correspondência direta: A como subestrutura de B.

    Cobre a maioria das reações bioisostéricas onde o scaffold é preservado e
    apenas um grupo funcional é adicionado/substituído.
    """
    match = mol_b.GetSubstructMatch(mol_a)
    if match and len(match) > 0:
        return set(match)
    return None


def _find_common_via_mcs(
    mol_a: Chem.Mol, mol_b: Chem.Mol
) -> set[int] | None:
    """
    Fallback: MCS com ringMatchesRingOnly + completeRingsOnly para impedir
    que o MCS "roube" átomos de anel para maximizar o match de forma irreal.
    """
    amap = _atom_map_a_to_b(mol_a, mol_b)
    if amap is None:
        return None
    return set(amap.values())


def _atom_map_a_to_b(mol_a: Chem.Mol, mol_b: Chem.Mol) -> dict[int, int] | None:
    """Mapeamento índice(A) → índice(B). Preferência: A⊂B, depois B⊂A, depois MCS."""
    match = mol_b.GetSubstructMatch(mol_a)
    if match:
        return {i: int(match[i]) for i in range(len(match))}

    match = mol_a.GetSubstructMatch(mol_b)
    if match:
        # match[i] = índice em A do átomo i de B
        return {int(match[i]): i for i in range(len(match))}

    try:
        mcs = rdFMCS.FindMCS(
            [mol_a, mol_b],
            timeout=60,
            atomCompare=rdFMCS.AtomCompare.CompareElements,
            bondCompare=rdFMCS.BondCompare.CompareOrder,
            ringMatchesRingOnly=True,
            completeRingsOnly=True,
        )
        if mcs.canceled or mcs.numAtoms == 0 or not mcs.smartsString:
            return None
        mcs_q = Chem.MolFromSmarts(mcs.smartsString)
        if mcs_q is None:
            return None
        match_a = mol_a.GetSubstructMatch(mcs_q)
        match_b = mol_b.GetSubstructMatch(mcs_q)
        if not match_a or not match_b or len(match_a) != len(match_b):
            return None
        return {int(match_a[i]): int(match_b[i]) for i in range(len(match_a))}
    except Exception:
        return None


def parse_operator_atom_idx(raw: str | None) -> int | None:
    """Extrai índice RDKit de rótulos tipo ADD_ATOM_OR_GROUP:a14:NH2."""
    if not raw:
        return None
    for part in str(raw).split(":"):
        if part.startswith("a") and part[1:].isdigit():
            return int(part[1:])
    return None


def _bonds_among_atoms(mol: Chem.Mol, atom_idxs: list[int]) -> list[int]:
    wanted = set(atom_idxs)
    out: list[int] = []
    for bond in mol.GetBonds():
        if bond.GetBeginAtomIdx() in wanted and bond.GetEndAtomIdx() in wanted:
            out.append(bond.GetIdx())
        elif bond.GetBeginAtomIdx() in wanted or bond.GetEndAtomIdx() in wanted:
            # incluir ligações do sítio modificado
            out.append(bond.GetIdx())
    return out


def compute_highlight_for_operator(
    mol_a: Chem.Mol,
    mol_b: Chem.Mol,
    operator: str | None,
) -> tuple[list[int], list[int]] | None:
    """
    Destaque cirúrgico a partir do índice do operador (átomo em A).

    - ADD*/INSERT*: átomos novos em B (+ ponto de ancoragem se mapeável)
    - DELETE*/UNINSERT*: vizinhos do átomo removido, mapeados para B
    - MUTATE*: átomo correspondente em B
    """
    op_atom = parse_operator_atom_idx(operator)
    if op_atom is None or operator is None:
        return None
    if op_atom < 0 or op_atom >= mol_a.GetNumAtoms():
        return None

    op_name = str(operator).split(":")[0].upper()
    amap = _atom_map_a_to_b(mol_a, mol_b)

    ha: list[int] = []
    if op_name.startswith("ADD") or (
        "INSERT" in op_name and not op_name.startswith("UN")
    ):
        if amap is not None:
            mapped_b = set(amap.values())
            ha = [i for i in range(mol_b.GetNumAtoms()) if i not in mapped_b]
            # Só ancora se não houver átomo novo (ex.: mutação disfarçada de add)
            if not ha and op_atom in amap:
                ha = [amap[op_atom]]
        if not ha:
            # fallback: diff clássico se pequeno
            return None
    elif op_name.startswith("DELETE") or op_name.startswith("UNINSERT"):
        neighbors_a = [
            n.GetIdx() for n in mol_a.GetAtomWithIdx(op_atom).GetNeighbors()
        ]
        if amap is not None:
            # Um único sítio: evita dois halos nas pontas da nova ligação
            mapped_neighbors = [amap[n] for n in neighbors_a if n in amap]
            ha = mapped_neighbors[:1]
        if not ha and amap is not None:
            if op_atom in amap:
                ha = [amap[op_atom]]
    elif op_name.startswith("MUTATE"):
        if amap is not None and op_atom in amap:
            ha = [amap[op_atom]]
    else:
        return None

    ha = sorted(set(ha))
    if not ha:
        return None
    # No máximo um átomo por ligação: dois halos nas pontas da mesma ligação
    # deixam vermelho dos dois lados da linha preta → ilusão de ligação dupla.
    ha = _thin_highlight_atoms(mol_b, ha)
    return ha, []


def _thin_highlight_atoms(mol: Chem.Mol, atom_idxs: list[int]) -> list[int]:
    """Remove átomos que formam arestas entre si, preservando um representante."""
    chosen: list[int] = []
    chosen_set: set[int] = set()
    for aidx in atom_idxs:
        atom = mol.GetAtomWithIdx(aidx)
        if any(n.GetIdx() in chosen_set for n in atom.GetNeighbors()):
            continue
        chosen.append(aidx)
        chosen_set.add(aidx)
    return chosen if chosen else atom_idxs[:1]


def compute_highlight_diff(
    mol_a: Chem.Mol, mol_b: Chem.Mol
) -> tuple[list[int], list[int]]:
    """
    Identifica em mol_b os átomos e ligações que diferem de mol_a.

    Estratégia em cascata:
    1. Correspondência direta de subestrutura (A ⊂ B).
    2. Fallback: MCS (ringMatchesRingOnly + completeRingsOnly).
    3. Se ambos falharem: destaca tudo em B e emite aviso.
    """
    common = _find_common_via_substruct(mol_a, mol_b)
    if common is None:
        common = _find_common_via_mcs(mol_a, mol_b)
    if common is None:
        print(
            "[Aviso highlight] Nenhuma correspondência encontrada; "
            "toda a molécula B será destacada.",
            flush=True,
        )
        return _all_atoms_and_bonds(mol_b)

    n_atoms = mol_b.GetNumAtoms()
    highlight_atoms = [i for i in range(n_atoms) if i not in common]
    highlight_bonds: list[int] = []
    # Ligações não entram no desenho (evitam falso "duplo"); átomos já bastam.
    if not highlight_atoms:
        print(
            "[Aviso highlight] Diferença vazia — molécula B parece idêntica a A.",
            flush=True,
        )
        return [], []

    highlight_atoms = _thin_highlight_atoms(mol_b, highlight_atoms)
    return highlight_atoms, highlight_bonds


def resolve_step_highlight(
    mol_a: Chem.Mol,
    mol_b: Chem.Mol,
    operator: str | None,
) -> tuple[list[int], list[int]]:
    """Prefere índice do operador; se falhar ou MCS for pequeno, usa diff."""
    guided = compute_highlight_for_operator(mol_a, mol_b, operator)
    if guided is not None:
        return guided

    ha, hb = compute_highlight_diff(mol_a, mol_b)
    # MCS amplo demais após encurtamento de cadeia → inútil para paper
    if len(ha) > 8:
        guided = compute_highlight_for_operator(mol_a, mol_b, operator)
        if guided is not None:
            return guided
    return ha, hb


def align_mol_b_to_a(mol_a: Chem.Mol, mol_b: Chem.Mol) -> Chem.Mol:
    """
    Alinha as coordenadas 2D de mol_b ao scaffold de mol_a via
    GenerateDepictionMatching2DStructure.

    Retorna uma cópia de mol_b com coordenadas atualizadas; se o alinhamento
    falhar, devolve mol_b com coordenadas 2D padrão.
    """
    ref = Chem.Mol(mol_a)
    if ref.GetNumConformers() == 0:
        rdDepictor.Compute2DCoords(ref)

    aligned = Chem.Mol(mol_b)
    try:
        rdDepictor.GenerateDepictionMatching2DStructure(aligned, ref)
    except Exception:
        rdDepictor.Compute2DCoords(aligned)

    return aligned


# ---------------------------------------------------------------------------
# Painel de molécula individual
# ---------------------------------------------------------------------------

def _draw_molecule_panel(
    mol_ax,
    step: MoleculeStep,
    i: int,
    n_steps: int,
    mol_prev: Chem.Mol | None = None,
    *,
    multi_property: bool = False,
) -> None:
    """Desenha um painel: moldura, imagem 2D (alinhada ao step anterior) e propriedades."""
    mol_ax.set_facecolor("white")
    mol_ax.set_axis_off()

    step_label, panel_face, panel_edge = _panel_label_and_style(i, n_steps)

    panel = FancyBboxPatch(
        (0.01, 0.01),
        0.98,
        0.98,
        boxstyle="round,pad=0.008,rounding_size=0.02",
        transform=mol_ax.transAxes,
        facecolor=panel_face,
        edgecolor=panel_edge,
        linewidth=0.75,
        zorder=0,
    )
    mol_ax.add_patch(panel)

    if mol_prev is not None:
        draw_mol = align_mol_b_to_a(mol_prev, step.mol)
        h_atoms, h_bonds = resolve_step_highlight(mol_prev, draw_mol, step.operator)
    else:
        draw_mol = step.mol
        h_atoms, h_bonds = [], []

    # Reserva mais espaço inferior quando multi-propriedade
    img_bottom = 0.30 if multi_property else 0.22
    img = draw_molecule_image(draw_mol, highlight_atoms=h_atoms, highlight_bonds=h_bonds)
    mol_ax.imshow(img, extent=(0.0, 1.0, img_bottom, 1.0), aspect="auto", zorder=1)

    mol_ax.text(
        0.04,
        0.96,
        step_label,
        transform=mol_ax.transAxes,
        ha="left",
        va="top",
        fontsize=7.2,
        fontweight="medium",
        color=TEXT_MUTED,
        zorder=2,
    )

    if multi_property:
        lines = [f"LogP {step.logp:.2f}"]
        if step.qed is not None:
            lines.append(f"QED {step.qed:.2f}")
        if step.tanimoto is not None:
            lines.append(f"Tan {step.tanimoto:.2f}")
        if step.sa is not None:
            lines.append(f"SA {step.sa:.2f}")
        if step.utility is not None:
            lines.append(f"U {step.utility:.2f}")
        prop_text = "  ·  ".join(lines)
        # Duas linhas se ficar longo
        if len(prop_text) > 42 and len(lines) >= 4:
            mid = (len(lines) + 1) // 2
            prop_text = "  ·  ".join(lines[:mid]) + "\n" + "  ·  ".join(lines[mid:])
        mol_ax.text(
            0.5,
            0.14,
            prop_text,
            transform=mol_ax.transAxes,
            ha="center",
            va="center",
            fontsize=6.4,
            fontweight="normal",
            color=TEXT_LOGP,
            zorder=2,
            linespacing=1.25,
        )
    else:
        mol_ax.text(
            0.5,
            0.11,
            f"LogP: {step.logp:.2f}",
            transform=mol_ax.transAxes,
            ha="center",
            va="center",
            fontsize=8.8,
            fontweight="normal",
            color=TEXT_LOGP,
            zorder=2,
        )


# ---------------------------------------------------------------------------
# Dataclass e CLI
# ---------------------------------------------------------------------------

@dataclass
class MoleculeStep:
    """Representa uma etapa válida da trajetória molecular."""

    step_index: int
    smiles: str
    mol: Chem.Mol
    logp: float
    qed: float | None = None
    tanimoto: float | None = None
    sa: float | None = None
    utility: float | None = None
    operator: str | None = None  # rótulo que PRODUZIU este SMILES (None/(start) no Source)


def format_operator_label(raw: str | None) -> str | None:
    """Formata rótulos RAUL (ex.: ADD_ATOM_OR_GROUP:a14:NH2 → ADD_ATOM_OR_GROUP: NH2 @ a14)."""
    if raw is None:
        return None
    text = str(raw).strip()
    if not text or text.lower() in {"(start)", "start", "none", "nan"}:
        return None
    parts = text.split(":")
    op = parts[0]
    atom = None
    detail = None
    for p in parts[1:]:
        if p.startswith("a") and p[1:].isdigit():
            atom = p
        else:
            detail = p
    if detail and atom:
        return f"{op}: {detail} @ {atom}"
    if atom:
        return f"{op} @ {atom}"
    if detail:
        return f"{op}: {detail}"
    return op


def build_arg_parser() -> argparse.ArgumentParser:
    """Configura os argumentos de linha de comando."""
    parser = argparse.ArgumentParser(
        description=(
            "Gera uma figura de refinamento molecular (grelha 2 colunas em serpente) "
            "a partir de uma sequência de SMILES."
        )
    )
    parser.add_argument(
        "--input",
        required=True,
        help="Caminho para o arquivo .txt, .smi ou .csv contendo a sequência de SMILES.",
    )
    parser.add_argument(
        "--output",
        required=True,
        help="Prefixo do arquivo de saída, sem extensão. Ex.: report_images/figura1",
    )
    parser.add_argument(
        "--smiles-column",
        default=None,
        help=(
            "Nome da coluna com SMILES em arquivos CSV. Se omitido, o script tenta "
            "detectar automaticamente."
        ),
    )
    parser.add_argument(
        "--column-width-cm",
        type=float,
        default=DEFAULT_COLUMN_WIDTH_CM,
        help="Largura de cada coluna da grelha em cm (a figura total ≈ 2×). Padrão: 8.5.",
    )
    parser.add_argument(
        "--dpi",
        type=int,
        default=DEFAULT_DPI,
        help="Resolução de exportação. Padrão: 300 DPI.",
    )
    parser.add_argument(
        "--transparent",
        action="store_true",
        help="Usa fundo transparente na exportação.",
    )
    parser.add_argument(
        "--label-reactions",
        action="store_true",
        help=(
            "LEGADO (bioisosterismo SMARTS antigo): rotula setas inferindo regras em "
            "REACTIONS_BIOISOSTERIC_LOGP. Não usar para trajetórias RAUL atuais."
        ),
    )
    parser.add_argument(
        "--label-operators",
        action="store_true",
        help=(
            "RAUL atual: lê a coluna 'operator' do CSV de trajetória e rotula cada seta "
            "com esse texto (formatado). Não infere SMARTS."
        ),
    )
    parser.add_argument(
        "--multi-property",
        action="store_true",
        help=(
            "Mostra LogP, QED, Tan, SA (e U se presente) em cada painel. "
            "Com CSV de trajetória (trajectory_full.csv), usa os valores do arquivo."
        ),
    )
    return parser


# ---------------------------------------------------------------------------
# Leitura de SMILES (txt / smi / csv)
# ---------------------------------------------------------------------------

def read_smiles_sequence(input_path: Path, smiles_column: str | None = None) -> list[str]:
    """
    Lê a sequência de SMILES preservando a ordem cronológica do arquivo.

    Formatos suportados:
    - .txt / .smi: um SMILES por linha
    - .csv: uma coluna com SMILES, com ou sem cabeçalho
    """
    records = read_trajectory_records(input_path, smiles_column=smiles_column)
    return [r["smiles"] for r in records]


def read_trajectory_records(
    input_path: Path, smiles_column: str | None = None
) -> list[dict]:
    """Lê SMILES (+ opcionalmente operator/logp/qed/tanimoto/sa/U) preservando ordem."""
    if not input_path.exists():
        raise FileNotFoundError(f"Arquivo não encontrado: {input_path}")

    suffix = input_path.suffix.lower()
    if suffix in {".txt", ".smi"}:
        return [{"smiles": s} for s in _read_text_smiles(input_path)]
    if suffix == ".csv":
        return _read_csv_trajectory(input_path, smiles_column=smiles_column)

    raise ValueError(
        f"Formato não suportado: {suffix}. Use arquivos .txt, .smi ou .csv."
    )


def _read_text_smiles(input_path: Path) -> list[str]:
    """Lê arquivos texto com um SMILES por linha."""
    smiles_list: list[str] = []

    try:
        with input_path.open("r", encoding="utf-8") as handle:
            for line_number, line in enumerate(handle, start=1):
                entry = line.strip()
                if not entry or entry.startswith("#"):
                    continue
                smiles_list.append(entry)
    except Exception as exc:
        raise ValueError(f"Erro ao ler arquivo de texto {input_path}: {exc}") from exc

    if not smiles_list:
        raise ValueError(f"Nenhum SMILES encontrado em {input_path}")

    return smiles_list


def _optional_float(row: dict, *keys: str) -> float | None:
    for key in keys:
        if key not in row or row[key] is None:
            continue
        text = str(row[key]).strip()
        if not text or text.lower() in {"nan", "none", ""}:
            continue
        try:
            return float(text)
        except ValueError:
            continue
    return None


def _read_csv_trajectory(
    input_path: Path, smiles_column: str | None = None
) -> list[dict]:
    """Lê CSV de trajetória (smiles + colunas opcionais de propriedades/operador)."""
    try:
        with input_path.open("r", encoding="utf-8", newline="") as handle:
            sample = handle.read(4096)
            handle.seek(0)

            try:
                dialect = csv.Sniffer().sniff(sample, delimiters=",;\t")
            except csv.Error:
                dialect = csv.excel

            has_header = False
            try:
                has_header = csv.Sniffer().has_header(sample)
            except csv.Error:
                has_header = False

            records: list[dict] = []
            if has_header:
                reader = csv.DictReader(handle, dialect=dialect)
                if not reader.fieldnames:
                    raise ValueError("Não foi possível identificar o cabeçalho do CSV.")

                field_map = {f.strip().lower(): f for f in reader.fieldnames}
                column_name = _select_smiles_column(reader.fieldnames, smiles_column)

                def _col(*names: str) -> str | None:
                    for n in names:
                        if n in field_map:
                            return field_map[n]
                    return None

                op_col = _col("operator", "op", "action", "label")
                for row in reader:
                    smi = str(row.get(column_name, "")).strip()
                    if not smi:
                        continue
                    rec: dict = {"smiles": smi}
                    if op_col and row.get(op_col) is not None:
                        rec["operator"] = str(row[op_col]).strip()
                    for src, dst in (
                        ("logp", "logp"),
                        ("qed", "qed"),
                        ("tanimoto", "tanimoto"),
                        ("tan", "tanimoto"),
                        ("sa", "sa"),
                        ("u", "utility"),
                        ("utility", "utility"),
                    ):
                        if src in field_map:
                            val = _optional_float(row, field_map[src])
                            if val is not None:
                                rec[dst] = val
                    records.append(rec)
            else:
                handle.seek(0)
                reader = csv.reader(handle, dialect=dialect)
                for row in reader:
                    if row and str(row[0]).strip():
                        records.append({"smiles": str(row[0]).strip()})
    except Exception as exc:
        raise ValueError(f"Erro ao ler CSV {input_path}: {exc}") from exc

    if not records:
        raise ValueError(f"Nenhum SMILES encontrado em {input_path}")

    return records


def _select_smiles_column(fieldnames: Iterable[str], smiles_column: str | None) -> str:
    """Escolhe a coluna correta de SMILES em arquivos CSV."""
    normalized_map = {field.strip().lower(): field for field in fieldnames}

    if smiles_column:
        key = smiles_column.strip().lower()
        if key not in normalized_map:
            available = ", ".join(fieldnames)
            raise ValueError(
                f"Coluna '{smiles_column}' não encontrada. Colunas disponíveis: {available}"
            )
        return normalized_map[key]

    for candidate in ("smiles", "smile", "canonical_smiles", "mol_smiles", "molecule"):
        if candidate in normalized_map:
            return normalized_map[candidate]

    return next(iter(fieldnames))


# ---------------------------------------------------------------------------
# Preparação de etapas moleculares
# ---------------------------------------------------------------------------

def prepare_molecule_steps(smiles_list: list[str]) -> tuple[list[MoleculeStep], list[str]]:
    """Compat: só SMILES → calcula LogP."""
    return prepare_molecule_steps_from_records([{"smiles": s} for s in smiles_list])


def prepare_molecule_steps_from_records(
    records: list[dict],
) -> tuple[list[MoleculeStep], list[str]]:
    """
    Converte registros (smiles + props/operator opcionais) em MoleculeStep.

    Se logp não vier no registro, calcula via Crippen.
    """
    steps: list[MoleculeStep] = []
    warnings: list[str] = []

    for idx, rec in enumerate(records, start=1):
        smiles = str(rec.get("smiles", "")).strip()
        if not smiles:
            warnings.append(f"Linha/etapa {idx}: entrada vazia ignorada.")
            continue

        try:
            mol = Chem.MolFromSmiles(smiles)
            if mol is None:
                warnings.append(f"Etapa {idx}: SMILES inválido ignorado -> {smiles}")
                continue

            rdDepictor.Compute2DCoords(mol)
            logp = rec.get("logp")
            if logp is None:
                logp = float(Crippen.MolLogP(mol))
            else:
                logp = float(logp)

            steps.append(
                MoleculeStep(
                    step_index=idx,
                    smiles=smiles,
                    mol=mol,
                    logp=logp,
                    qed=rec.get("qed"),
                    tanimoto=rec.get("tanimoto"),
                    sa=rec.get("sa"),
                    utility=rec.get("utility"),
                    operator=rec.get("operator"),
                )
            )
        except Exception as exc:
            warnings.append(
                f"Etapa {idx}: falha ao processar o SMILES '{smiles}'. Motivo: {exc}"
            )

    if not steps:
        raise ValueError("Nenhum SMILES válido foi encontrado no arquivo de entrada.")

    return steps, warnings


# ---------------------------------------------------------------------------
# Renderização de molécula (rdMolDraw2D)
# ---------------------------------------------------------------------------

def draw_molecule_image(
    mol: Chem.Mol,
    width: int = 1100,
    height: int = 780,
    highlight_atoms: list[int] | None = None,
    highlight_bonds: list[int] | None = None,
):
    """
    Desenha a molécula com RDKit e retorna a imagem como array RGBA.

    Preserva as coordenadas 2D já existentes no mol (não recomputa),
    o que é essencial para manter o alinhamento feito por align_mol_b_to_a.

    Destaque: círculos semi-transparentes sobrepostos via PIL — sem highlightBonds
    do rdMolDraw2D. No RDKit, highlight de ligação (e o auto-highlight entre átomos
    adjacentes quando highlightBonds está vazio) desenha bordas paralelas que
    parecem ligação dupla sobre ligações simples.
    """
    ha = [int(i) for i in dict.fromkeys(highlight_atoms or [])]
    _ = highlight_bonds  # ignorado de propósito (compat. de assinatura)

    drawer = rdMolDraw2D.MolDraw2DCairo(width, height)
    options = drawer.drawOptions()
    options.clearBackground = False
    options.padding = 0.06
    options.bondLineWidth = 2.75
    options.minFontSize = 18
    options.maxFontSize = 32
    options.fixedBondLength = 34
    options.additionalAtomLabelPadding = 0.12
    options.addAtomIndices = False

    # Sem highlights do RDKit — só o esqueleto com ordem de ligação correta.
    draw_mol = rdMolDraw2D.PrepareMolForDrawing(Chem.Mol(mol))
    drawer.DrawMolecule(draw_mol)
    drawer.FinishDrawing()

    base = Image.open(BytesIO(drawer.GetDrawingText())).convert("RGBA")
    if not ha:
        return np.asarray(base, dtype=np.float32) / 255.0

    # Círculos ATRÁS da molécula: a ligação simples continua uma única linha
    # por cima do halo (sem borda vermelha paralela fingindo dupla).
    underlay = Image.new("RGBA", base.size, (0, 0, 0, 0))
    canvas = ImageDraw.Draw(underlay)
    radius = max(16, int(round(min(width, height) * 0.024)))
    r, g, b = (
        int(HIGHLIGHT_ATOM_RGB[0] * 255),
        int(HIGHLIGHT_ATOM_RGB[1] * 255),
        int(HIGHLIGHT_ATOM_RGB[2] * 255),
    )
    fill = (r, g, b, 120)
    n_atoms = draw_mol.GetNumAtoms()
    for aidx in ha:
        if aidx < 0 or aidx >= n_atoms:
            continue
        pt = drawer.GetDrawCoords(aidx)
        x, y = float(pt.x), float(pt.y)
        canvas.ellipse(
            [x - radius, y - radius, x + radius, y + radius],
            fill=fill,
        )
    composed = Image.alpha_composite(underlay, base)
    return np.asarray(composed, dtype=np.float32) / 255.0


# ---------------------------------------------------------------------------
# Estilo de publicação (Matplotlib rcParams)
# ---------------------------------------------------------------------------

def _apply_publication_rcparams() -> None:
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": [
                "Helvetica Neue",
                "Helvetica",
                "Arial",
                "DejaVu Sans",
            ],
            "figure.facecolor": "white",
            "savefig.facecolor": "white",
            "axes.facecolor": "white",
            "axes.linewidth": 0,
        }
    )


def _save_figure_outputs(
    fig: plt.Figure,
    output_prefix: Path,
    dpi: int,
    transparent: bool,
) -> tuple[Path, Path]:
    png_path = output_prefix.with_suffix(".png")
    tiff_path = output_prefix.with_suffix(".tiff")
    save_kwargs = {
        "dpi": dpi,
        "bbox_inches": "tight",
        "pad_inches": 0.02,
        "transparent": transparent,
    }
    fig.savefig(png_path, format="png", **save_kwargs)
    fig.savefig(tiff_path, format="tiff", **save_kwargs)
    plt.close(fig)
    return png_path, tiff_path


# ---------------------------------------------------------------------------
# Montagem da figura final
# ---------------------------------------------------------------------------

def _draw_arrow_label(
    fig: plt.Figure,
    ax_a: plt.Axes,
    ax_b: plt.Axes,
    k: int,
    n: int,
    label: str,
    fontsize: float = 5.0,
) -> None:
    lx, ly = _reaction_label_fig_coords(ax_a, ax_b, fig, k, n, label, fontsize)
    fig.text(
        lx,
        ly,
        label,
        ha="center",
        va="center",
        rotation=0,
        fontsize=fontsize,
        color="#2a2a2a",
        clip_on=False,
        zorder=60,
        bbox={
            "boxstyle": "round,pad=0.35",
            "facecolor": "white",
            "edgecolor": "#cccccc",
            "linewidth": 0.45,
            "alpha": 0.96,
        },
    )


def create_publication_figure(
    steps: list[MoleculeStep],
    output_prefix: Path,
    dpi: int = DEFAULT_DPI,
    column_width_cm: float = DEFAULT_COLUMN_WIDTH_CM,
    transparent: bool = False,
    label_reactions: bool = False,
    label_operators: bool = False,
    multi_property: bool = False,
) -> tuple[Path, Path]:
    """Grelha serpente (2 colunas); setas só horizontais ou verticais entre etapas consecutivas."""
    output_prefix.parent.mkdir(parents=True, exist_ok=True)
    _apply_publication_rcparams()

    n = len(steps)
    nrows = _nrows_two_column(n)
    figure_width_in = column_width_cm * CM_TO_INCH * 2.0
    step_height_in = 2.35 if multi_property else 2.15
    figure_height_in = nrows * step_height_in

    fig = plt.figure(
        figsize=(figure_width_in, figure_height_in),
        dpi=dpi,
        constrained_layout=False,
    )
    gs = fig.add_gridspec(
        nrows=nrows,
        ncols=2,
        hspace=0.40 if multi_property else 0.36,
        wspace=0.26,
    )

    axes_by_index: list[plt.Axes | None] = [None] * n
    occupied: set[tuple[int, int]] = set()

    if n == 1:
        ax0 = fig.add_subplot(gs[0, :])
        _draw_molecule_panel(
            ax0, steps[0], 0, n, mol_prev=None, multi_property=multi_property
        )
        axes_by_index[0] = ax0
        occupied.add((0, 0))
        occupied.add((0, 1))
    else:
        for i in range(n):
            r, c = _grid_cell_snake(i, n)
            ax = fig.add_subplot(gs[r, c])
            prev = steps[i - 1].mol if i > 0 else None
            _draw_molecule_panel(
                ax, steps[i], i, n, mol_prev=prev, multi_property=multi_property
            )
            axes_by_index[i] = ax
            occupied.add((r, c))

        for r in range(nrows):
            for cc in range(2):
                if (r, cc) not in occupied:
                    ax_e = fig.add_subplot(gs[r, cc])
                    ax_e.set_axis_off()
                    ax_e.set_facecolor("white")

    fig.subplots_adjust(left=0.03, right=0.97, top=0.98, bottom=0.02)

    for k in range(n - 1):
        ax_a = axes_by_index[k]
        ax_b = axes_by_index[k + 1]
        if ax_a is None or ax_b is None:
            continue
        xy_a, xy_b = _connection_fractions_snake(k, k + 1, n)
        con = ConnectionPatch(
            xyA=xy_a,
            xyB=xy_b,
            coordsA="axes fraction",
            coordsB="axes fraction",
            axesA=ax_a,
            axesB=ax_b,
            arrowstyle="-|>",
            shrinkA=4,
            shrinkB=4,
            mutation_scale=12,
            linewidth=1.75,
            facecolor=MIT_BLUE,
            edgecolor=MIT_BLUE,
            clip_on=False,
            zorder=50,
        )
        fig.add_artist(con)

    if label_operators and label_reactions:
        print(
            "[Aviso] --label-operators e --label-reactions ambos ativos; "
            "usando apenas --label-operators (RAUL).",
            flush=True,
        )
        label_reactions = False

    if label_operators and n > 1:
        reaction_fontsize = 4.8
        for k in range(n - 1):
            ax_a = axes_by_index[k]
            ax_b = axes_by_index[k + 1]
            if ax_a is None or ax_b is None:
                continue
            # Operador na linha do produto (steps[k+1]) descreve a transição k→k+1
            label = format_operator_label(steps[k + 1].operator) or "?"
            _draw_arrow_label(fig, ax_a, ax_b, k, n, label, reaction_fontsize)
            if label == "?":
                print(
                    f"[Aviso] Seta etapa {k}\u2192{k+1}: coluna operator ausente/vazia.",
                    flush=True,
                )

    if label_reactions and n > 1:
        reactions = _load_reactions_bioisosterism()
        reaction_fontsize = 5.0
        for k in range(n - 1):
            ax_a = axes_by_index[k]
            ax_b = axes_by_index[k + 1]
            if ax_a is None or ax_b is None:
                continue
            rule = infer_bioisosterism_rule(
                steps[k].smiles, steps[k + 1].smiles, reactions=reactions
            )
            label = rule if rule is not None else "?"
            _draw_arrow_label(fig, ax_a, ax_b, k, n, label, reaction_fontsize)
            if rule is None:
                print(
                    f"[Aviso] Seta etapa {k}\u2192{k+1}: nenhuma das 12 regras reproduz B "
                    "a partir de A (com filtros do ambiente).",
                    flush=True,
                )

    return _save_figure_outputs(fig, output_prefix, dpi, transparent)


def main() -> None:
    """Fluxo principal do script."""
    parser = build_arg_parser()
    args = parser.parse_args()

    input_path = Path(args.input)
    output_prefix = Path(args.output)

    try:
        records = read_trajectory_records(
            input_path=input_path,
            smiles_column=args.smiles_column,
        )
        steps, warnings = prepare_molecule_steps_from_records(records)

        multi_property = bool(args.multi_property)
        if args.label_operators and not any(s.operator for s in steps):
            print(
                "[Aviso] --label-operators pedido, mas nenhuma coluna operator foi lida.",
                flush=True,
            )
        if multi_property and not any(
            s.qed is not None or s.tanimoto is not None or s.sa is not None for s in steps
        ):
            print(
                "[Aviso] --multi-property: CSV sem QED/Tan/SA; painéis terão só LogP "
                "(+U se presente).",
                flush=True,
            )

        png_path, tiff_path = create_publication_figure(
            steps=steps,
            output_prefix=output_prefix,
            dpi=args.dpi,
            column_width_cm=args.column_width_cm,
            transparent=args.transparent,
            label_reactions=args.label_reactions,
            label_operators=args.label_operators,
            multi_property=multi_property,
        )
    except Exception as exc:
        print(f"[ERRO] {exc}")
        raise SystemExit(1) from exc

    print(f"[OK] Figura gerada com {len(steps)} etapa(s) válida(s).")
    print(f"[OK] PNG salvo em: {png_path}")
    print(f"[OK] TIFF salvo em: {tiff_path}")

    if warnings:
        print("\nAvisos durante o processamento:")
        for message in warnings:
            print(f"- {message}")


if __name__ == "__main__":
    main()
