# REINVENT4 baseline — C1+SA

Self-contained REINVENT4 experiment under `Reinvent4/` (RAUL_MI release).

For protocol checklist, prior requirements, and version notes, see
**`REPRODUCIBILITY.md`** and **`EXTERNAL_DEPENDENCIES.md`**.
For scientific results, read the [paper](https://doi.org/10.1002/minf.70068).

## Task

Success criterion (C1+SA sweet spot):

```text
LogP ∈ [2, 3]  ∧  QED ≥ 0.75  ∧  Tanimoto(lead) ≥ 0.70  ∧  SA ≤ 4.0
```

- TRN/TST (read-only): `datasets/dopamine/Dopamine_{TRN,TST}_foldN.csv`
- Protocol: **Mol2Mol** (conditioned analogues) → RL on LogP+QED+SA → C1+SA eval per lead
- Learning strategy: **DAP**; published fold TOMLs use `batch_size=2`, `max_steps=100`, seed **42**

## Environment

Requires an external REINVENT4 installation (priors are **not** bundled).

```bash
conda activate reinvent4
reinvent --version   # expected: REINVENT 4.7.15 (see env_notes/)

export REINVENT_INSTALL=/path/to/REINVENT4
ls "$REINVENT_INSTALL/priors/mol2mol_medium_similarity.prior"
```

Optional: `export REINVENT4_DEVICE=cpu` (or `cuda:0`).

## Run one fold

```bash
conda activate reinvent4
cd Reinvent4
./scripts/run_one.sh --dataset dopamine --fold 1
```

Conservative knobs (example):

```bash
N_SEEDS=16 BATCH_SIZE=2 MAX_STEPS=50 ./scripts/run_one.sh --dataset dopamine --fold 1
```

Manual steps:

```bash
python scripts/00_prepare_data.py --dataset dopamine --fold 1 --n-seeds 16
python scripts/01_write_configs.py --run-id dopamine_fold1 --batch-size 2 --max-steps 50
python scripts/02_reinforce.py --run-id dopamine_fold1
python scripts/03_eval_tst.py --run-id dopamine_fold1
```

Results land under `results/<run_id>/` (e.g. `results/dopamine_fold1/`).  
Checkpoints `*.chkpt` are **gitignored** and remain local if you already trained them.

Official TOMLs for all folds are under `configs/`.

## RL curves (optional)

`scripts/04_plot_rl_curves.py` does not depend on `src/`:

```bash
conda activate reinvent4
cd Reinvent4
python scripts/04_plot_rl_curves.py \
  --log logs/dopamine_fold1_train.log \
  --out results/dopamine_fold1/rl_training_curves.png \
  --title "Mol2Mol RL — Dopamine fold1"
```

Fallback if the log lacks `Score: … Step:` lines:

```bash
python scripts/04_plot_rl_curves.py \
  --csv results/dopamine_fold1/train_1.csv \
  --out results/dopamine_fold1/rl_training_curves.png
```

Also writes `rl_training_curves.csv`. Use `--no-nll` to omit the Agent NLL axis.

## Layout

```text
Reinvent4/
  README.md
  REPRODUCIBILITY.md
  EXTERNAL_DEPENDENCIES.md
  env_notes/
  src/          # paths, C1+SA helpers, TOML templates
  scripts/      # prepare → configs → RL → eval → plots
  configs/      # fold TOMLs / JSON (reference external prior)
  data/         # prepare meta; raw .smi (often local)
  models/       # *.chkpt (local; gitignored)
  results/      # evaluation artefacts
  logs/
```

## Memory note

Mol2Mol multiplies `smiles_file × batch_size` each step. Large `(N_seeds × batch_size)`
settings can peak at tens of GiB. This baseline keeps `batch_size=2` and modest seed counts.

## What this is not

Not iterative Lameijer/RAUL refinement. It is Mol2Mol generation plus C1+SA scoring/filtering.
