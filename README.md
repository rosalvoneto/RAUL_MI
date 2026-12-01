<p align="center">
  <img src="GraphicalAbstract_RAUL_final.png" alt="Graphical abstract of RAUL" width="92%"/>
</p>

<h1 align="center">RAUL</h1>

<p align="center">
  <strong>Reinforcement Learning Approach for Evolutionary Updates Led by Physicochemical Rules for Molecular Refinement</strong>
</p>

<p align="center">
  <em>Molecular Informatics</em><br/>
  <a href="https://doi.org/10.1002/minf.70068">https://doi.org/10.1002/minf.70068</a>
</p>

<p align="center">
  <a href="https://doi.org/10.1002/minf.70068"><img src="https://img.shields.io/badge/DOI-10.1002%2Fminf.70068-blue.svg" alt="DOI"/></a>
  <img src="https://img.shields.io/badge/journal-Molecular%20Informatics-0B3D91.svg" alt="Molecular Informatics"/>
  <img src="https://img.shields.io/badge/python-3.10%2B-3776AB.svg" alt="Python"/>
</p>

---

## About this repository

This package provides the **code, datasets, configurations, and reproduction scripts** that accompany the RAUL paper.

For scientific motivation, experimental design, and reported outcomes, please read the open-access article:

**→ [Read the paper (DOI: 10.1002/minf.70068)](https://doi.org/10.1002/minf.70068)**

This README focuses on **how to run** the methods. It intentionally does **not** reproduce manuscript text, abstracts, or result tables.

---

## Contents

| Path | Role |
|------|------|
| `RAUL/` | Masked-PPO policy, molecular environment, training & evaluation |
| `Greedy/` | Independent greedy-slot0 baseline on the same action space |
| `DrugEx/` | Graph B / Murcko baseline configs, scripts, and docs |
| `Reinvent4/` | Mol2Mol + DAP baseline configs, scripts, and docs |
| `datasets/` | Portable CV folds (`dopamine/`, `zinc_small/`) |
| `Evaluation/` | Shared metric scripts and regenerated table builders |
| `Supporting_Information/` | Supplementary package materials |
| `environment/` | Dependency notes for RAUL, DrugEx, and REINVENT4 |
| `reproduction/` | Optional local clean-room artefacts (caches ignored by Git) |

**Not distributed via Git (kept locally / external):** large DrugEx `*.pkg` weights, REINVENT4 `*.chkpt` checkpoints, and the external Mol2Mol prior. See `DrugEx/REPRODUCIBILITY.md`, `Reinvent4/REPRODUCIBILITY.md`, and `Reinvent4/EXTERNAL_DEPENDENCIES.md`.

---

## Requirements (RAUL & Greedy)

```bash
cd RAUL_MI
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Notes:

- Python ≥ 3.10 recommended (paper runs used 3.12).
- RDKit must expose Contrib **SA_Score**.
- Training/evaluation scripts force CPU via `CUDA_VISIBLE_DEVICES=""` for protocol fidelity.

DrugEx and REINVENT4 use **separate** conda environments documented under `environment/` and each package’s `env_notes/`.

---

## Run RAUL

Work from the repository root with the venv active.

### Train (example: Dopamine fold 1)

```bash
python -m RAUL.train \
  --train_csv datasets/dopamine/Dopamine_TRN_fold1.csv \
  --test_csv  datasets/dopamine/Dopamine_TST_fold1.csv \
  --seed 42 \
  --use_action_mask \
  --output_dir RAUL/results/dopamine_fold1_run
```

Key defaults match the published protocol (`max_steps=10`, `max_epoch=12`, hidden layers `[512, 256]`, DummyVectorEnv, action mask on). See `RAUL/README.md` for the full flag list.

### Evaluate (argmax over masked logits)

```bash
python -m RAUL.evaluate_argmax \
  --run_dir RAUL/results/dopamine_fold1 \
  --test_csv datasets/dopamine/Dopamine_TST_fold1.csv \
  --checkpoint last
```

### Stochastic generation (T = 1, N = 32)

```bash
python -m RAUL.generation.stochastic_sampler \
  --run_dir RAUL/results/dopamine_fold1 \
  --test_csv datasets/dopamine/Dopamine_TST_fold1.csv \
  --train_csv datasets/dopamine/Dopamine_TRN_fold1.csv \
  --temperature 1.0 \
  --n_samples 32 \
  --seed 12345 \
  --output_dir RAUL/results/dopamine_fold1_temperature_last
```

ZINC Small folds use `datasets/zinc_small/Zinc_Small_{TRN,TST}_foldN.csv` with the same commands.

---

## Run Greedy (slot 0)

Greedy does **not** load a PPO policy. It ranks immediate successors with the same utility and success criterion as RAUL.

```bash
python -m Greedy.evaluate \
  --test_csv datasets/dopamine/Dopamine_TST_fold1.csv \
  --max_steps 10 \
  --output_dir Greedy/results/dopamine_fold1
```

Outputs: `greedy_results.csv`, `greedy_report.txt`, `meta.json`.

---

## Run DrugEx (Graph B / Murcko)

DrugEx is **not** executed from the RAUL venv. Use the dedicated conda environment and the configs shipped in this package.

```bash
conda activate drugex
cd DrugEx
./scripts/run_one.sh --dataset dopamine --fold 1 --protocol graph_b
```

Protocol details, versions, and limitations: **`DrugEx/REPRODUCIBILITY.md`**.  
Large pretrained / FT / RL `*.pkg` files are gitignored; place them under `DrugEx/models/` and `DrugEx/pretrained/` locally (or download as described in `DrugEx/env_notes/`).

---

## Run REINVENT4 (Mol2Mol / DAP)

Requires an external REINVENT4 install (prior **not** bundled).

```bash
conda activate reinvent4
export REINVENT_INSTALL=/path/to/REINVENT4   # must contain priors/mol2mol_medium_similarity.prior
cd Reinvent4
./scripts/run_one.sh --dataset dopamine --fold 1
```

Official TOMLs live under `Reinvent4/configs/`.  
Checkpoints `*.chkpt` are gitignored and remain on your machine if you already generated them.  
Full checklist: **`Reinvent4/REPRODUCIBILITY.md`** and **`Reinvent4/EXTERNAL_DEPENDENCIES.md`**.

---

## Data layout

Portable fold CSVs:

```text
datasets/dopamine/Dopamine_{TRN,TST}_fold{1..5}.csv
datasets/zinc_small/Zinc_Small_{TRN,TST}_fold{1..5}.csv
```

Historical filename mapping (legacy `_100_ok_` tokens in archived run metadata) is documented in `HISTORICAL_PATH_RECORDS.md`. Runtime code uses the portable names above.

---

## Citation

If you use this code, please cite the journal article:

```text
de Oliveira Neto, R. F.; Alencar Filho, E. B.
RAUL: Reinforcement Learning Approach for Evolutionary Updates Led by
Physicochemical Rules for Molecular Refinement.
Molecular Informatics. DOI: 10.1002/minf.70068
https://doi.org/10.1002/minf.70068
```

(Exact bibliographic details follow the publisher’s final citation format.)

---

## License & third-party software

- RAUL / Greedy code in this repository: see project license file if present, otherwise contact the authors.
- **DrugEx**, **REINVENT4**, and pretrained priors remain under their respective upstream licenses; this package only ships configs, scripts, and documentation needed for protocol-level reproduction.

---

## Contact

Questions about the software package: open a GitHub issue on this repository.  
Questions about the science: see the corresponding author information in the [article](https://doi.org/10.1002/minf.70068).
