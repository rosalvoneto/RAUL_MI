# RAUL

Reinforcement learning package for **multi-property molecular refinement** with a
Masked-PPO policy and an evolutionary mutation action space.

**Success criterion (defaults):**

```text
LogP ∈ [2, 3]  ∧  QED ≥ 0.75  ∧  Tanimoto(lead) ≥ 0.70  ∧  SA ≤ 4.0
```

Utility guiding search / slot ranking (product form):

```text
U = f_LogP · f_QED · f_Tanimoto · f_SA
```

For scientific results and discussion, see the
[paper](https://doi.org/10.1002/minf.70068).

## Theoretical inspiration

The nine parametric graph-edit operators follow the spirit of Lameijer et al.
(2006), *Journal of Chemical Information and Modeling*,
[DOI 10.1021/ci050369d](https://doi.org/10.1021/ci050369d). Citation belongs in
documentation and code comments — not in module filenames.

SA Score uses the Ertl & Schuffenhauer implementation shipped with RDKit Contrib.

## Layout

```text
RAUL/
  env/
    evolutionary_mutation_refinement_env.py   # Gymnasium env (slots + mask)
    evolutionary_mutation_actions.py          # 9 mutation operators
    action_validator.py                       # sanitization / filters
    multi_property_utility.py                 # joint utility + binary success
    sa_score.py                               # SA Score wrapper
  models/
    masked_ppo_policy.py
    action_masking.py
    custom_logger.py                          # TensorBoard + epoch CSV
  generation/
    stochastic_sampler.py                     # temperature sampling (T=1, N=32, …)
  plotting/
    plot_train_reward.py
  smiles_utils.py                             # local SMILES / fingerprint helpers
  train.py
  evaluate.py
  evaluate_argmax.py
  README.md
```

`RAUL/` is self-contained: it does **not** import from other project packages.
Third-party deps (RDKit, PyTorch, Tianshou, Gymnasium, …) and CSVs under
`datasets/` are expected at the repository root.

## Dependencies

- Python ≥ 3.10
- RDKit (with `Contrib/SA_Score`)
- PyTorch, Tianshou, Gymnasium
- NumPy, Pandas, Matplotlib, TensorBoard

## Train

From the repository root (project venv active):

```bash
python -m RAUL.train \
  --train_csv datasets/dopamine/Dopamine_TRN_fold1.csv \
  --test_csv  datasets/dopamine/Dopamine_TST_fold1.csv \
  --seed 42 \
  --use_action_mask \
  --output_dir RAUL/results/dopamine_fold1_run
```

ZINC Small:

```bash
python -m RAUL.train \
  --train_csv datasets/zinc_small/Zinc_Small_TRN_fold1.csv \
  --test_csv  datasets/zinc_small/Zinc_Small_TST_fold1.csv \
  --seed 42 \
  --use_action_mask \
  --output_dir RAUL/results/zinc_small_fold1
```

Ablation without logit masking:

```bash
python -m RAUL.train --no-use_action_mask --output_dir RAUL/results/zinc_small_fold1_nomask
```

Key defaults match the published protocol: `max_steps=10`, `max_epoch=12`,
`n_test=20` (in-training test envs), DummyVectorEnv (serial), `seed=42`, action mask on.
Training scripts force CPU (`CUDA_VISIBLE_DEVICES=""`) for protocol fidelity.

Artifacts under `--output_dir`:

| File | Role |
|------|------|
| `best_policy.pth` / `last_policy.pth` | Checkpoints |
| `meta.json` | Hyperparameters + paths |
| `epoch_metrics.csv` | Per-epoch train/test reward |
| `run_info.json` | Git / argv snapshot |
| `train.log` | Console log |

## Evaluate

Prefer the **last** checkpoint for reporting (held-out TST is not used for selection):

```bash
python -m RAUL.evaluate_argmax \
  --run_dir RAUL/results/dopamine_fold1 \
  --test_csv datasets/dopamine/Dopamine_TST_fold1.csv \
  --checkpoint last
```

`evaluate.py` also compares Greedy-slot0 and masked Random on the same environment
when you want that three-way baseline in one run.

## Stochastic generation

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

## Plot

```bash
python -m RAUL.plotting.plot_train_reward \
  --csv RAUL/results/dopamine_fold1/epoch_metrics.csv \
  --output RAUL/results/dopamine_fold1/train_reward.png \
  --train_only
```

## Batch scripts

Helpers under `Evaluation/scripts/` (from repo root):

```bash
Evaluation/scripts/run_raul_temperature_folds_last.sh
Evaluation/scripts/run_raul_argmax_eval_folds.sh
```

## Notes

- Published reporting uses `last_policy.pth` (final epoch), not early-stopped `best_policy.pth`.
- Training seed **42**; stochastic generation seed **12345** (as used in the manuscript protocol).
- Archived `meta.json` / logs may still mention legacy absolute paths from the
  original development machine; runtime code uses portable `datasets/` paths.
