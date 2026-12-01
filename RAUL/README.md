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
  plotting/
    plot_train_reward.py
  smiles_utils.py                             # local SMILES / fingerprint helpers
  train.py
  evaluate.py
  README.md
```

`RAUL/` is self-contained: it does **not** import from other project packages.
Third-party deps (RDKit, PyTorch, Tianshou, Gymnasium, …) and dataset CSVs under
`dataset/` are expected at the repository root.

## Dependencies

- Python ≥ 3.10
- RDKit (with `Contrib/SA_Score`)
- PyTorch, Tianshou, Gymnasium
- NumPy, Pandas, Matplotlib, TensorBoard

## Train

From the repository root (with the project venv active):

```bash
python -m RAUL.train \
  --train_csv dataset/CV-5-ScaffoldSplit-v2-Small/Zinc_Small_TRN_fold1.csv \
  --test_csv  dataset/CV-5-ScaffoldSplit-v2-Small/Zinc_Small_TST_fold1.csv \
  --seed 42 \
  --use_action_mask \
  --output_dir RAUL/results/zinc_small_fold1
```

Ablation without logit masking:

```bash
python -m RAUL.train --no-use_action_mask --output_dir RAUL/results/zinc_small_fold1_nomask
```

Key defaults match the validated ZINC Small fold1 protocol: `max_steps=10`,
`max_epoch=12`, `n_test=20` (in-training test envs), DummyVectorEnv (serial),
`seed=42`, action mask on.

Artifacts written under `--output_dir`:

| File | Role |
|------|------|
| `best_policy.pth` / `last_policy.pth` | Checkpoints |
| `meta.json` | Hyperparameters + paths |
| `epoch_metrics.csv` | Per-epoch train/test reward |
| `run_info.json` | Git / argv snapshot |
| `train.log` | Console log |

## Evaluate

Prefer **last** checkpoint for reporting (held-out TST is not used for selection):

```bash
python -m RAUL.evaluate \
  --run_dir RAUL/results/zinc_small_fold1 \
  --test_csv dataset/CV-5-ScaffoldSplit-v2-Small/Zinc_Small_TST_fold1.csv \
  --checkpoint last
```

Compares RAUL/PPO, Greedy-slot0 (immediate best utility), and masked Random on the
same environment.

## Plot

```bash
python -m RAUL.plotting.plot_train_reward \
  --csv RAUL/results/zinc_small_fold1/epoch_metrics.csv \
  --output RAUL/results/zinc_small_fold1/train_reward.png \
  --train_only
```

## Reference numbers (ZINC Small fold1, Masked, seed=42)

| Metric | Value |
|--------|-------|
| `best_reward` | ≈ 0.1607 @ epoch 10 |
| PPO success | 16 / 38 |
| Greedy-slot0 | 16 / 38 |
| Random | 2 / 38 |

## Manuscript reproducibility (Rev_v4)

The submitted paper reports RAUL with the **final training checkpoint**
(`last_policy.pth`, epoch 12, no early stopping). Training seed **42**;
stochastic generation (§4.2) seed **12345**; Random baseline in argmax eval seed
**123**.

### Canonical result artifacts (use these, not legacy CSVs)

| Paper section | Metric | Location |
|---------------|--------|----------|
| §4.2 Tables 4–5 | Pooled T=1, N=32 | `RAUL/results/{zinc_small,dopamine}_fold{1-5}_temperature_last/metrics_T1_N32_summary.json` |
| §4.3 Table 6 | Lead-level argmax / Greedy / Random | `RAUL/results/{zinc_small,dopamine}_fold{1-5}/eval_results_ARGMAX.csv` |
| Figure 2 | Train reward mean ± std (10 folds) | `RAUL/results/{zinc_small,dopamine}_fold{1-5}/epoch_metrics.csv` |
| §4.4 Figure 6 | Example trajectory | `RAUL/results/dopamine_fold1/trajectory_figure_candidate/` |

### Scripts

```bash
# T=1 generation with last_policy.pth (writes *_temperature_last/, does not touch *_temperature/)
Evaluation/run_raul_temperature_folds_last.sh

# Argmax / Greedy / Random on full TST (LAST checkpoint)
Evaluation/run_raul_argmax_eval_folds.sh
```

### Legacy (do not cite for paper numbers)

- `RAUL/results/*_temperature/` — T=1 runs with **`best_policy.pth`**
- `Evaluation/paper_tables_legacy_best/` — CSV aggregates from `*_temperature/`
  (see that folder’s README). Exception: `table_argmax_ppo_vs_greedy_random.csv`
  is LAST-based and matches Table 6.

A clean public release repo (post-acceptance) should include only `*_temperature_last/`,
checkpoints, and scripts aligned to the table above—not the legacy folders.

Reference commit at audit: `c65d46a65c7b6f44d4a31458f7ab3475b02b57fc`.
