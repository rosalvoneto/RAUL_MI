# Greedy

Baseline **Greedy-slot0** independente sobre o espaço de mutações evolutivas
do RAUL (mesma env, mesma utilidade, mesmo critério C1+SA).

Não treina nada e não carrega política PPO. Apenas importa `RAUL/` em modo
leitura.

## Rodar

Na raiz do repositório (venv do projeto):

```bash
python -m Greedy.evaluate \
  --test_csv dataset/CV-5-ScaffoldSplit-v2-Small/Zinc_Small_TST_fold1.csv \
  --max_steps 10 \
  --output_dir Greedy/results/zinc_small_fold1
```

Saídas em `--output_dir`: `greedy_results.csv`, `greedy_report.txt`, `meta.json`.

## Critério de sucesso

Default = C1+SA. Para mudar limiares, use as flags CLI (`--logp_min`, …) —
detalhes no cabeçalho de `evaluate.py`.
