# DrugEx baseline — C1+SA

Self-contained DrugEx experiment under `DrugEx/` (RAUL_MI release).

For protocol checklist and version notes, see **`REPRODUCIBILITY.md`**.
For scientific results and discussion, read the [paper](https://doi.org/10.1002/minf.70068).

## Task

Success criterion (C1+SA sweet spot):

```text
LogP ∈ [2, 3]  ∧  QED ≥ 0.75  ∧  Tanimoto(lead) ≥ 0.70  ∧  SA ≤ 4.0
```

Portable data paths:

- TRN: `datasets/dopamine/Dopamine_TRN_foldN.csv`
- TST: `datasets/dopamine/Dopamine_TST_foldN.csv`

(Resolved by `src/paths.py`.)

## Is this Lameijer-style refinement?

**No.** Upstream DrugEx ([CDDLeiden/DrugEx](https://github.com/CDDLeiden/DrugEx),
[docs](https://cddleiden.github.io/DrugEx/docs/use.html)) provides:

| DrugEx capability | Lameijer-style refinement? |
|---|---|
| *De novo* generation (RNN / Transformer) | No |
| Multi-objective RL over a generator | No |
| Scaffold / fragment-constrained generation (Graph Transformer) | Closest analogue, but still substructure-conditioned generation — not step-wise lead editing |

There is no iterative “refinement” API like the Lameijer-9 operators used by RAUL.
The published baseline protocol here is **Graph B**: Graph Transformer fine-tune + RL,
Murcko fragment conditioning at evaluation (`frag_mode: murcko`), N=32 per lead.

## Environment (dedicated conda)

Do **not** install DrugEx into the RAUL venv.

```bash
conda create -n drugex python=3.10 -y
conda activate drugex
conda install -y -c conda-forge rdkit pandas numpy scikit-learn matplotlib tqdm pyyaml
pip install --index-url https://download.pytorch.org/whl/cpu torch
pip install "git+https://github.com/CDDLeiden/DrugEx.git@master"
```

See `env_notes/` and `../environment/DrugEx_environment.yml`. Graph runs may require
`numpy<2`. CPU path uses `src/cpu_patch.py` when CUDA is unavailable.

## Hyperparameters (`config.yaml`)

FT / RL / eval defaults (RNN and Graph) and C1+SA criteria live in `config.yaml`.
Scripts read this file; CLI flags or env vars in `run_one.sh` override fields.

```bash
./scripts/run_one.sh --dataset dopamine --fold 1 --protocol graph_b --config config.yaml
```

## How to run

```bash
conda activate drugex
cd DrugEx

# One fold × protocol
./scripts/run_one.sh --dataset dopamine --fold 1 --protocol rnn      # RNN free gen
./scripts/run_one.sh --dataset dopamine --fold 1 --protocol graph_a  # Graph pretrained + Murcko
./scripts/run_one.sh --dataset dopamine --fold 1 --protocol graph_b  # Graph FT + RL + Murcko
./scripts/run_one.sh --dataset zinc --fold 3 --protocol all

# Cross-validation
./scripts/run_cv.sh --dataset dopamine --protocol rnn
FOLDS=1 ./scripts/run_cv.sh --dataset dopamine --protocol graph_b
```

Zenodo downloads run only when `.pkg` / `.vocab` files are missing (`--force` on `01*` scripts).

Manual steps (hyperparameters from `config.yaml`):

```bash
python scripts/00_prepare_data.py --dataset dopamine --fold 1
python scripts/01_download_pretrained.py
python scripts/02_preprocess.py --run-id dopamine_fold1
python scripts/03_finetune.py --run-id dopamine_fold1
python scripts/04_reinforce.py --run-id dopamine_fold1
python scripts/05_eval_tst_fold1.py --run-id dopamine_fold1
```

Typical outputs:

- RNN: `results/<run_id>_rnn_c1sa/`
- Graph A: `results/<run_id>_graph_pretrained_fragcond_murcko/`
- Graph B: `results/<run_id>_graph_rl_fragcond_murcko/`

Large `*.pkg` weights are **gitignored** and stay on your machine (or are downloaded locally).

## Layout

```text
DrugEx/
  README.md
  REPRODUCIBILITY.md
  config.yaml
  env_notes/
  src/          # C1+SA scoring, RL env helpers, CPU patch
  scripts/      # prepare → download → preprocess → FT → RL → eval
  data/         # prepare meta / encoded (generated)
  pretrained/   # Papyrus weights (local / download)
  models/       # FT/RL checkpoints (local; gitignored *.pkg)
  results/      # evaluation artefacts
```

## Limitations

1. DrugEx is generative / *de novo* RL; RAUL is masked refinement over Lameijer successors.
2. During RL training, Tanimoto-to-lead is **not** in the reward (no episode lead); it enters at evaluation.
3. Graph similarity uses **scaffold/fragment conditioning**, not Tanimoto in the RL reward.
4. Finite sampling budget (`n_per_lead` / pool size) affects observed success rates.
5. Numerical comparison with RAUL/Greedy is **not** apple-to-apple.
