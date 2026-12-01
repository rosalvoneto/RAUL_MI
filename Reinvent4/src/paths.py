"""Caminhos do experimento Reinvent4 (tudo sob Reinvent4/), paramétricos por run_id."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

REINVENT4_ROOT = Path(__file__).resolve().parent.parent
REPO_ROOT = REINVENT4_ROOT.parent

DATA_DIR = REINVENT4_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
CONFIGS_DIR = REINVENT4_ROOT / "configs"
MODELS_DIR = REINVENT4_ROOT / "models"
RESULTS_DIR = REINVENT4_ROOT / "results"
LOGS_DIR = REINVENT4_ROOT / "logs"

# Instalação externa do REINVENT4 (não é copiada; só referenciada)
REINVENT_INSTALL = Path(
    os.environ.get("REINVENT_INSTALL", "/home/cobra/Git/REINVENT4")
).expanduser()
DEFAULT_PRIOR = REINVENT_INSTALL / "priors" / "mol2mol_medium_similarity.prior"

DEFAULT_RUN_ID = "dopamine_fold1"
DEFAULT_DEVICE = os.environ.get("REINVENT4_DEVICE", "cpu")

DATASET_SPECS = {
    "dopamine": {
        "dir": REPO_ROOT / "datasets" / "dopamine",
        "trn": "Dopamine_TRN_fold{fold}.csv",
        "tst": "Dopamine_TST_fold{fold}.csv",
    },
    "zinc": {
        # Alinhado ao RAUL zinc_small_* (não Zinc_1000 full).
        "dir": REPO_ROOT / "datasets" / "zinc_small",
        "trn": "Zinc_Small_TRN_fold{fold}.csv",
        "tst": "Zinc_Small_TST_fold{fold}.csv",
    },
}


def make_run_id(dataset: str, fold: int) -> str:
    ds = dataset.lower().strip()
    if ds not in DATASET_SPECS:
        raise ValueError(f"dataset desconhecido: {dataset} (use {list(DATASET_SPECS)})")
    if fold < 1 or fold > 5:
        raise ValueError("fold deve ser 1..5")
    return f"{ds}_fold{fold}"


def parse_run_id(run_id: str) -> tuple[str, int]:
    rid = run_id.strip().lower()
    if "_fold" not in rid:
        raise ValueError(f"run_id inválido (espere <dataset>_foldN): {run_id}")
    ds, fold_s = rid.rsplit("_fold", 1)
    if ds not in DATASET_SPECS:
        raise ValueError(f"dataset em run_id desconhecido: {ds}")
    fold = int(fold_s)
    if fold < 1 or fold > 5:
        raise ValueError("fold deve ser 1..5")
    return ds, fold


def resolve_split_csvs(dataset: str, fold: int) -> tuple[Path, Path]:
    ds = dataset.lower().strip()
    if ds not in DATASET_SPECS:
        raise ValueError(f"dataset desconhecido: {dataset}")
    spec = DATASET_SPECS[ds]
    trn = spec["dir"] / spec["trn"].format(fold=fold)
    tst = spec["dir"] / spec["tst"].format(fold=fold)
    return trn, tst


def default_tst_csv(run_id: str) -> Path:
    ds, fold = parse_run_id(run_id)
    return resolve_split_csvs(ds, fold)[1]


@dataclass(frozen=True)
class RunPaths:
    run_id: str

    @property
    def trn_smi(self) -> Path:
        return RAW_DIR / f"{self.run_id}_TRN.smi"

    @property
    def tst_smi(self) -> Path:
        return RAW_DIR / f"{self.run_id}_TST.smi"

    @property
    def trn_seeds_smi(self) -> Path:
        """Subset pequeno de seeds para Mol2Mol RL (anti-OOM)."""
        return RAW_DIR / f"{self.run_id}_TRN_seeds.smi"

    @property
    def prepare_meta(self) -> Path:
        return DATA_DIR / f"{self.run_id}_prepare_meta.txt"

    @property
    def train_toml(self) -> Path:
        return CONFIGS_DIR / f"{self.run_id}_train.toml"

    @property
    def eval_toml(self) -> Path:
        return CONFIGS_DIR / f"{self.run_id}_eval.toml"

    @property
    def train_json(self) -> Path:
        return CONFIGS_DIR / f"{self.run_id}_train.json"

    @property
    def eval_json(self) -> Path:
        return CONFIGS_DIR / f"{self.run_id}_eval.json"

    @property
    def agent_chkpt(self) -> Path:
        return MODELS_DIR / f"{self.run_id}_mol2mol_RL.chkpt"

    @property
    def train_summary_prefix(self) -> Path:
        return self.results_dir / "train"

    @property
    def eval_csv(self) -> Path:
        return self.results_dir / "generated_raw.csv"

    @property
    def train_log(self) -> Path:
        return LOGS_DIR / f"{self.run_id}_train.log"

    @property
    def eval_log(self) -> Path:
        return LOGS_DIR / f"{self.run_id}_eval.log"

    @property
    def tb_logdir(self) -> Path:
        return LOGS_DIR / f"tb_{self.run_id}"

    @property
    def results_dir(self) -> Path:
        return RESULTS_DIR / self.run_id

    @property
    def run_meta(self) -> Path:
        return MODELS_DIR / f"{self.run_id}_mol2mol_RL_run_meta.json"


def get_run_paths(run_id: str | None = None) -> RunPaths:
    return RunPaths(run_id=run_id or DEFAULT_RUN_ID)


def add_run_id_arg(parser) -> None:
    parser.add_argument(
        "--run-id",
        type=str,
        default=DEFAULT_RUN_ID,
        help=f"Prefixo do experimento (default: {DEFAULT_RUN_ID})",
    )
