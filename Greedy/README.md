# Greedy

Independent **Greedy-slot0** baseline on the same evolutionary mutation action
space as RAUL (same environment, same utility, same C1+SA success criterion).

It does **not** train a model and does **not** load a PPO policy. It only imports
`RAUL/` in read-only mode.

## Run

From the repository root (project venv active):

```bash
python -m Greedy.evaluate \
  --test_csv datasets/dopamine/Dopamine_TST_fold1.csv \
  --max_steps 10 \
  --output_dir Greedy/results/dopamine_fold1
```

ZINC Small example:

```bash
python -m Greedy.evaluate \
  --test_csv datasets/zinc_small/Zinc_Small_TST_fold1.csv \
  --max_steps 10 \
  --output_dir Greedy/results/zinc_small_fold1
```

Outputs under `--output_dir`: `greedy_results.csv`, `greedy_report.txt`, `meta.json`.

## Success criterion

Default = C1+SA. To change thresholds, use the CLI flags (`--logp_min`, …) —
see the header of `evaluate.py`.
