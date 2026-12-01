"""Gera TOMLs Mol2Mol (RL + sampling) com knobs anti-OOM e scoring C1 parcial.

Nota: Tan vs lead fica na eval Python (como no DrugEx); RL usa LogP+QED+SA.
"""

from __future__ import annotations

from pathlib import Path


def write_train_toml(
    path: Path,
    *,
    prior_file: Path,
    agent_file: Path,
    smiles_file: Path,
    chkpt_file: Path,
    summary_csv_prefix: Path,
    tb_logdir: Path,
    json_out: Path,
    device: str,
    batch_size: int,
    max_steps: int,
    min_steps: int = 1,
    sigma: float = 128.0,
    rate: float = 0.0001,
) -> None:
    """Mol2Mol staged_learning.

    Memória ≈ O(N_seeds × batch_size). Smoke seguro: N=8, batch_size=2 → 16 seqs/step.
    """
    text = f"""# Auto-gerado por scripts/01_write_configs.py
# prior/agent apontam para a instalação externa REINVENT4 (não copiados)
run_type = "staged_learning"
device = "{device}"
tb_logdir = "{tb_logdir}"
json_out_config = "{json_out}"

[parameters]
summary_csv_prefix = "{summary_csv_prefix}"
use_checkpoint = false
purge_memories = true
prior_file = "{prior_file}"
agent_file = "{agent_file}"
smiles_file = "{smiles_file}"
sample_strategy = "multinomial"
distance_threshold = 100
batch_size = {batch_size}
unique_sequences = true
randomize_smiles = false

[learning_strategy]
type = "dap"
sigma = {sigma}
rate = {rate}

[diversity_filter]
type = "PenalizeSameSmiles"
penalty_multiplier = 0.5

[[stage]]
chkpt_file = "{chkpt_file}"
termination = "simple"
max_score = 0.99
min_steps = {min_steps}
max_steps = {max_steps}

[stage.scoring]
type = "geometric_mean"

[[stage.scoring.component]]
[stage.scoring.component.SlogP]
[[stage.scoring.component.SlogP.endpoint]]
name = "logp_alvo"
weight = 1.0
transform.type = "double_sigmoid"
transform.low = 2.0
transform.high = 3.0
transform.coef_div = 100.0
transform.coef_si = 150.0
transform.coef_se = 150.0

[[stage.scoring.component]]
[stage.scoring.component.QED]
[[stage.scoring.component.QED.endpoint]]
name = "qed"
weight = 1.0

[[stage.scoring.component]]
[stage.scoring.component.SAScore]
[[stage.scoring.component.SAScore.endpoint]]
name = "sa"
weight = 1.0
transform.type = "reverse_sigmoid"
transform.high = 4.0
transform.low = 1.0
transform.k = 0.5
"""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text.lstrip(), encoding="utf-8")


def write_eval_toml(
    path: Path,
    *,
    model_file: Path,
    smiles_file: Path,
    output_file: Path,
    json_out: Path,
    device: str,
    num_smiles: int,
) -> None:
    text = f"""# Auto-gerado — sampling Mol2Mol por lead (TST)
run_type = "sampling"
device = "{device}"
json_out_config = "{json_out}"

[parameters]
model_file = "{model_file}"
smiles_file = "{smiles_file}"
sample_strategy = "multinomial"
temperature = 1.0
num_smiles = {num_smiles}
unique_molecules = true
randomize_smiles = false
output_file = "{output_file}"
"""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text.lstrip(), encoding="utf-8")
