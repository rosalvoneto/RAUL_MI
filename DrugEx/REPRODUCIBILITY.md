# DrugEx reproducibility (Graph B / Murcko)

**Status of this task:** DrugEx was **not executed** during the RAUL_MI
Dopamine fold-1 clean-room reproduction. This document audits whether a third
party has enough material to reproduce the published Graph B / Murcko protocol.

## Purpose

Baseline generative protocol for comparison with RAUL multi-property refinement.
Final paper protocol: **Graph Transformer**, fine-tune + RL, **Murcko** fragment
conditioning at evaluation (`frag_mode: murcko`), N=32 candidates per lead.

## Final protocol (from `config.yaml` + run metadata)

| Stage | Setting | Evidence |
|-------|---------|----------|
| Seed | 42 | `config.yaml` |
| FT epochs | 20 | `config.yaml` `graph.finetune.epochs`; FT `*_run_meta.json` |
| FT batch size | 16 | `config.yaml`; FT meta |
| FT patience | 8 | `config.yaml` |
| RL epochs | 30 | `config.yaml` `graph.reinforce.epochs` |
| RL batch size | 16 | `config.yaml` |
| RL n_samples | 128 | `config.yaml` |
| Eval frag mode | murcko | `config.yaml`; `drugex_graph_fragcond_run_info.json` |
| Eval N per lead | 32 | `config.yaml` `graph.eval.n_per_lead`; run_info |
| Success criteria | LogP∈[2,3], QED≥0.75, Tan≥0.70, SA≤4 | `config.yaml` |

## Data

Portable package paths (operational):

```text
datasets/dopamine/Dopamine_TRN_foldN.csv
datasets/dopamine/Dopamine_TST_foldN.csv
```

Resolved by `DrugEx/src/paths.py` (`DATASET_SPECS["dopamine"]`).

Historical provenance (do not rewrite): prepare_meta / run_info may still record
legacy `Dopamine_100_ok_*.csv` paths from the original development runs. Runtime
code uses `datasets/dopamine/Dopamine_{TRN,TST}_foldN.csv`.

Prepared fold artefacts live under `DrugEx/data/` (including
`*_prepare_meta.txt` and encoded graph data where present).

## Code / configs present

- `DrugEx/config.yaml`
- `DrugEx/src/` (scoring, paths, CPU patch)
- `DrugEx/scripts/` (`00`–`05`, `run_one.sh`, `run_cv.sh`, graph helpers)
- Models: `models/dopamine_fold*_graph_FT.pkg`, `*_graph_RL.pkg`, fit TSV/log, run_meta
- Results: `results/*_graph_rl_fragcond_murcko/` including `metrics_N32_*`,
  `per_lead_*.csv`, `drugex_graph_fragcond_run_info.json`

## Dependencies and versions

Documented in `env_notes/conda_setup.md` and `env_notes/environment.yml`
(also mirrored under `../environment/`).

| Component | Recorded value | Notes |
|-----------|----------------|-------|
| Python | 3.10 (env create) | `conda_setup.md` / `environment.yml` |
| DrugEx | 3.4.8 (git master @ bf61ce7…) | `conda_setup.md` |
| PyTorch | not pinned to an exact build in yml | install via pip CPU/CUDA wheels; **not recorded** as a single hash |
| RDKit | conda-forge (exact pin **not recorded**) | declare “not recorded” beyond channel |
| NumPy | `<2` required for Graph | `conda_setup.md` |
| Pretrained Graph | `Papyrus05.5_graph_trans_PT` (Zenodo 10.5281/zenodo.7085421) | `conda_setup.md` |

Where an exact version is absent from provenance files, it is listed as
**not recorded** rather than inferred.

## External dependencies

- DrugEx package from GitHub (`CDDLeiden/DrugEx`)
- Papyrus pretrained Graph Transformer weights (Zenodo)
- Optional GPU (published fold1 Graph run used CUDA on an RTX 4050 laptop)

## Commands to reproduce one fold (not run in this task)

```bash
conda activate drugex
cd DrugEx
./scripts/run_one.sh --dataset dopamine --fold 1 --protocol graph_b
```

Or step-wise via `00_prepare_data.py` → preprocess → FT → RL → eval (see README).

## Expected outputs

Under `results/dopamine_fold1_graph_rl_fragcond_murcko/`:

- `metrics_N32_summary.json` / `metrics_N32_per_analog.csv`
- `generated_candidates.csv`, `per_lead_best.csv`
- `drugex_graph_fragcond_run_info.json`

## Determinism limitations

Stochastic generation, GPU/CPU numerics, and DrugEx sampling make exact bit-level
reproduction of SMILES pools unlikely. Protocol-level and metric-level
reproduction is the intended target.

## Explicit non-execution note

**DrugEx was not executed as part of the RAUL_MI Dopamine fold-1 clean-room task.**
