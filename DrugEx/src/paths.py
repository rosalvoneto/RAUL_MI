"""Caminhos do experimento DrugEx (tudo sob DrugEx/), paramétricos por run_id."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

DRUGEX_ROOT = Path(__file__).resolve().parent.parent
REPO_ROOT = DRUGEX_ROOT.parent

DATA_DIR = DRUGEX_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
ENCODED_DIR = DATA_DIR / "encoded"
PRETRAINED_DIR = DRUGEX_ROOT / "pretrained"
MODELS_DIR = DRUGEX_ROOT / "models"
RESULTS_DIR = DRUGEX_ROOT / "results"
LOGS_DIR = DRUGEX_ROOT / "logs"

# Prefixo / defaults (compatível com artefatos já gerados)
DEFAULT_RUN_ID = "dopamine_fold1"
RUN_PREFIX = DEFAULT_RUN_ID  # alias legado

DEFAULT_TRN_CSV = (
    REPO_ROOT
    / "datasets"
    / "dopamine"
    / "Dopamine_TRN_fold1.csv"
)
DEFAULT_TST_CSV = (
    REPO_ROOT
    / "datasets"
    / "dopamine"
    / "Dopamine_TST_fold1.csv"
)

PRETRAINED_PKG = PRETRAINED_DIR / "Papyrus05.5_smiles_rnn_GRU_PT.pkg"
PRETRAINED_VOCAB = PRETRAINED_DIR / "Papyrus05.5_smiles_rnn_GRU_PT.vocab"

GRAPH_PRETRAINED_DIR = PRETRAINED_DIR / "graph"
GRAPH_PRETRAINED_PKG = GRAPH_PRETRAINED_DIR / "Papyrus05.5_graph_trans_PT.pkg"
GRAPH_PRETRAINED_VOCAB = GRAPH_PRETRAINED_DIR / "Papyrus05.5_graph_trans_PT.vocab"

# Aliases legados (apontam para DEFAULT_RUN_ID)
FT_MODEL_PREFIX = MODELS_DIR / f"{DEFAULT_RUN_ID}_rnn_FT"
RL_MODEL_PREFIX = MODELS_DIR / f"{DEFAULT_RUN_ID}_rnn_RL"
GRAPH_ENCODED_DIR = ENCODED_DIR / "graph"
GRAPH_FT_MODEL_PREFIX = MODELS_DIR / f"{DEFAULT_RUN_ID}_graph_FT"
GRAPH_RL_MODEL_PREFIX = MODELS_DIR / f"{DEFAULT_RUN_ID}_graph_RL"

DATASET_SPECS = {
    "dopamine": {
        "dir": REPO_ROOT / "datasets" / "dopamine",
        "trn": "Dopamine_TRN_fold{fold}.csv",
        "tst": "Dopamine_TST_fold{fold}.csv",
    },
    "zinc": {
        # Alinhado ao RAUL/REINVENT4 (Zinc Small, não Zinc_1000 full).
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
    """Parse 'dopamine_fold1' → ('dopamine', 1)."""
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
    """Paths isolados por run_id (ex.: dopamine_fold1, zinc_fold3)."""

    run_id: str

    @property
    def trn_tsv(self) -> Path:
        return RAW_DIR / f"{self.run_id}_TRN.tsv"

    @property
    def tst_tsv(self) -> Path:
        return RAW_DIR / f"{self.run_id}_TST.tsv"

    @property
    def trn_for_drugex(self) -> Path:
        return RAW_DIR / f"{self.run_id}_TRN_for_drugex.tsv"

    @property
    def prepare_meta(self) -> Path:
        return DATA_DIR / f"{self.run_id}_prepare_meta.txt"

    @property
    def rnn_train(self) -> Path:
        return ENCODED_DIR / f"{self.run_id}_train_smiles.txt"

    @property
    def rnn_test(self) -> Path:
        return ENCODED_DIR / f"{self.run_id}_test_smiles.txt"

    @property
    def rnn_encoded_prefix(self) -> Path:
        return ENCODED_DIR / self.run_id

    @property
    def rnn_ft_prefix(self) -> Path:
        return MODELS_DIR / f"{self.run_id}_rnn_FT"

    @property
    def rnn_rl_prefix(self) -> Path:
        return MODELS_DIR / f"{self.run_id}_rnn_RL"

    @property
    def rnn_rl_pkg(self) -> Path:
        return Path(str(self.rnn_rl_prefix) + ".pkg")

    @property
    def rnn_results_dir(self) -> Path:
        # legado fold1: dopamine_fold1_c1sa; novos: {run_id}_rnn_c1sa
        legacy = RESULTS_DIR / f"{self.run_id}_c1sa"
        if self.run_id == DEFAULT_RUN_ID and legacy.is_dir():
            return legacy
        return RESULTS_DIR / f"{self.run_id}_rnn_c1sa"

    @property
    def graph_encoded_dir(self) -> Path:
        return ENCODED_DIR / "graph"

    @property
    def graph_train(self) -> Path:
        return self.graph_encoded_dir / f"{self.run_id}_graph_train.tsv"

    @property
    def graph_test(self) -> Path:
        return self.graph_encoded_dir / f"{self.run_id}_graph_test.tsv"

    @property
    def graph_ft_prefix(self) -> Path:
        return MODELS_DIR / f"{self.run_id}_graph_FT"

    @property
    def graph_rl_prefix(self) -> Path:
        return MODELS_DIR / f"{self.run_id}_graph_RL"

    @property
    def graph_rl_pkg(self) -> Path:
        return Path(str(self.graph_rl_prefix) + ".pkg")

    def graph_results_dir(self, tag: str = "rl", frag_mode: str = "murcko") -> Path:
        return RESULTS_DIR / f"{self.run_id}_graph_{tag}_fragcond_{frag_mode}"


def get_run_paths(run_id: str | None = None) -> RunPaths:
    return RunPaths(run_id=run_id or DEFAULT_RUN_ID)


def add_run_id_arg(parser) -> None:
    parser.add_argument(
        "--run-id",
        type=str,
        default=DEFAULT_RUN_ID,
        help=f"Prefixo do experimento (default: {DEFAULT_RUN_ID})",
    )
