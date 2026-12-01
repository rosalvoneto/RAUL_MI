# REINVENT4 reproducibility (Mol2Mol / DAP)

**Status of this task:** REINVENT4 was **not executed** during the RAUL_MI
Dopamine fold-1 clean-room reproduction. This document audits whether a third
party has enough material to reproduce the published Mol2Mol/DAP protocol.

## Final protocol

| Setting | Value | Evidence |
|---------|-------|----------|
| Generator | Mol2Mol | TOMLs / run_meta |
| Learning strategy | DAP (`type = "dap"`) | `configs/dopamine_fold*_train.toml` |
| Seed | 42 | `models/dopamine_fold1_mol2mol_RL_run_meta.json` |
| Batch size | 2 | train TOML `batch_size = 2` |
| Max RL steps | 100 | train TOML `max_steps = 100` |
| Prior / agent init | `mol2mol_medium_similarity.prior` | TOML + `EXTERNAL_DEPENDENCIES.md` |
| Checkpoint | stage final `*_mol2mol_RL.chkpt` | models/ |
| Device (TOML) | cpu | train TOML (may override via env) |

Scoring components in stage: SlogP (double sigmoid 2–3), QED, SAScore (reverse
sigmoid high=4).

## Data

Operational mapping:

```text
datasets/dopamine/Dopamine_{TRN,TST}_foldN.csv
```

via `Reinvent4/src/paths.py`. Prepared `.smi` seeds under `data/raw/`;
`data/dopamine_fold*_prepare_meta.txt` retains historical CSV names.

## Code / configs present

- `Reinvent4/src/`
- Scripts `00_prepare_data.py` … `04_plot_rl_curves.py`, `run_one.sh`
- Official TOMLs/JSON for all 10 folds under `configs/`
- Checkpoints `models/*_mol2mol_RL.chkpt` + run_meta
- Results N=32 under `results/*/` (`metrics_N32_*`, curves, `run_info.json`)
- Logs under `logs/` (used for SI curves)

## Dependencies and versions

| Component | Recorded value | Notes |
|-----------|----------------|-------|
| REINVENT4 CLI | **4.7.15** | `env_notes/conda_setup.md` / `../environment/REINVENT4_conda_setup.md` |
| Conda env | `reinvent4` | setup notes |
| Python / RDKit / Torch exact pins | **not recorded** in package notes beyond CLI version | should be captured in a future lockfile if required |
| Prior file hash | **not recorded** | external; see below |

## External prior (not bundled)

- Expected name: `mol2mol_medium_similarity.prior`
- Default path: `$REINVENT_INSTALL/priors/mol2mol_medium_similarity.prior`
- Default `REINVENT_INSTALL=/home/cobra/Git/REINVENT4` (override with env var)
- **Not copied** into RAUL_MI (license / redistribution). See
  `EXTERNAL_DEPENDENCIES.md`.
- User must supply a licensed REINVENT4 install; do not download/alter the prior
  from this reproduction task.

## Commands to reproduce one fold (not run in this task)

```bash
conda activate reinvent4
export REINVENT_INSTALL=/path/to/REINVENT4
cd Reinvent4
./scripts/run_one.sh --dataset dopamine --fold 1
```

Manual steps: `00_prepare_data.py` → `01_write_configs.py` → `02_reinforce.py` →
`03_eval_tst.py` (optionally `04_plot_rl_curves.py`).

## Expected outputs

- `models/dopamine_fold1_mol2mol_RL.chkpt`
- `results/dopamine_fold1/metrics_N32_summary.json`
- `results/dopamine_fold1/rl_training_curves.*`
- `logs/dopamine_fold1_train.log`

## Stochastic limitations

Mol2Mol sampling and RL updates are stochastic; exact SMILES identity is not
guaranteed across hardware. Protocol hyperparameters and artefact layout are
fixed by the TOMLs in this package.

## Explicit non-execution note

**REINVENT4 was not executed as part of the RAUL_MI Dopamine fold-1 clean-room task.**
