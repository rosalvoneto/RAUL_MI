# REPRODUCTION_REPORT — RAUL_MI Dopamine fold 1 (clean-room)

**Date:** 2026-11-30 → 2026-12-01  
**Root:** `/home/cobra/Git/RAUL_MI`  
**Overall status:** **SUCCESS** (all success conditions met)  
**Primary reproduction class:** **EXACT**

---

## 1. Escopo

Reprodução clean-room de **RAUL** (Masked-PPO) e **Greedy-slot0** no **Dopamine fold 1**, dentro do pacote portátil `RAUL_MI`:

1. Renomear CSVs Dopamine (`_100_ok_` → nomes portáteis) sem alterar conteúdo.
2. Atualizar referências **operacionais**; preservar registros **históricos**.
3. Documentar DrugEx / REINVENT4 **sem executá-los**.
4. Reavaliar checkpoint canônico (ARGMAX) → 25/40.
5. Retreinar RAUL com protocolo idêntico (seed 42, 12 épocas, CPU).
6. Avaliar política retreinada (ARGMAX) + Greedy (sem Random).
7. Geração estocástica T=1, N=32, seed=12345.
8. Validar isolamento de escrita e integridade canônica.

**Fora de escopo (proibido nesta tarefa):** executar DrugEx, REINVENT4 ou Random; `pip`/`conda` install; downloads; escrita fora de `RAUL_MI`; sobrescrever `RAUL/results/**` canônicos.

---

## 2. Alterações realizadas

| Área | Ação |
|------|------|
| `datasets/dopamine/` | Renomeação dos 10 CSVs; hashes SHA-256 preservados |
| Refs operacionais | `DrugEx/src/paths.py`, `Reinvent4/src/paths.py`, scripts `Evaluation/scripts/*`, READMEs, `MANIFEST.csv`, `HISTORICAL_PATH_RECORDS.md` |
| Docs baseline | `DrugEx/REPRODUCIBILITY.md`, `Reinvent4/REPRODUCIBILITY.md` (auditoria; **não execução**) |
| `reproduction/dopamine_fold1/` | Preflight, checkpoint_eval, retrain, retrain_eval, generation_T1_N32, validation, este relatório |
| Caches | Somente sob `reproduction/{tmp,cache}/` |

Nenhuma alteração em `/home/cobra/Git/RLDeNovo` (código/dados canônicos). Python usado apenas para execução: `/home/cobra/Git/RLDeNovo/venv/bin/python`.

---

## 3. Tabela de renomeação

| Antes | Depois |
|-------|--------|
| `Dopamine_100_ok_TRN_fold1.csv` | `Dopamine_TRN_fold1.csv` |
| `Dopamine_100_ok_TRN_fold2.csv` | `Dopamine_TRN_fold2.csv` |
| `Dopamine_100_ok_TRN_fold3.csv` | `Dopamine_TRN_fold3.csv` |
| `Dopamine_100_ok_TRN_fold4.csv` | `Dopamine_TRN_fold4.csv` |
| `Dopamine_100_ok_TRN_fold5.csv` | `Dopamine_TRN_fold5.csv` |
| `Dopamine_100_ok_TST_fold1.csv` | `Dopamine_TST_fold1.csv` |
| `Dopamine_100_ok_TST_fold2.csv` | `Dopamine_TST_fold2.csv` |
| `Dopamine_100_ok_TST_fold3.csv` | `Dopamine_TST_fold3.csv` |
| `Dopamine_100_ok_TST_fold4.csv` | `Dopamine_TST_fold4.csv` |
| `Dopamine_100_ok_TST_fold5.csv` | `Dopamine_TST_fold5.csv` |

Destino: `datasets/dopamine/`.  
Origem histórica (MANIFEST `origin`): `dataset/CV-5_Dopamine-ScaffoldSplit-v2/…`.

---

## 4. Hashes antes / depois

Hashes SHA-256 **idênticos** antes e depois do rename (e reconfirmados na Fase 9):

| Arquivo portátil | SHA-256 |
|------------------|---------|
| `Dopamine_TRN_fold1.csv` | `29b97956b5b0de05dc8898824a37912fdaf314a1bdb8c302074f7afa596b60db` |
| `Dopamine_TRN_fold2.csv` | `922faa0abc3a52953ff8738353019dca5ca5d371636334ae4b0d58cf36d408e5` |
| `Dopamine_TRN_fold3.csv` | `9f2a50f16599796e06b3002111b7f1fd18054289e0d896f2b3f9382adbd577ba` |
| `Dopamine_TRN_fold4.csv` | `f5144bff968a3e73720c3090c80651917474bab20b668e7969984d234ab2389f` |
| `Dopamine_TRN_fold5.csv` | `1714983c2ed512b6bc6d73e6a04d19da055df731aec4bce47877759f6e2a5fd8` |
| `Dopamine_TST_fold1.csv` | `b0ad063650e60e605b2cc4eecdef098b3c41436e5e4b3265a0feb3f42d409d54` |
| `Dopamine_TST_fold2.csv` | `badc7b7cff39f2c1108df754d61055d6136072b209ccc20b7ec2db11fd934d26` |
| `Dopamine_TST_fold3.csv` | `57f68199a4ee700e0b048e7fb8e8d3abb5f23f147043be61cf2dcbec2ed99261` |
| `Dopamine_TST_fold4.csv` | `4adadac256f5f412624018e8095e79208bf4ad3e1a0a1de7ac54242918a161d9` |
| `Dopamine_TST_fold5.csv` | `680df203db715c1b18c07d11bf5a6266e339c0615a3d3fe3314f80a2a819d97e` |

Evidências: `preflight/hashes_before.sha256`, `preflight/hashes_after.sha256`, `preflight/rename_hash_audit.txt`, `validation/hashes_now.sha256` (diff vazio vs after).

---

## 5. Referências operacionais corrigidas

Runtime aponta para `datasets/dopamine/Dopamine_{TRN,TST}_foldN.csv`:

- `DrugEx/src/paths.py`, `Reinvent4/src/paths.py`
- `Evaluation/scripts/run_raul_folds.sh`, `run_raul_argmax_eval_folds.sh`, `run_raul_temperature_folds_last.sh`, `run_shared_metrics_T1_tables.sh`, `run_shared_metrics_baselines_tables.py`
- `DrugEx/README.md`, `Reinvent4/README.md`
- `MANIFEST.csv` (`destination` = nomes portáteis)
- `HISTORICAL_PATH_RECORDS.md` (mapeamento histórico → portátil)

Auditoria `_100_ok_` em `*.{py,sh,yaml,yml,toml}`: **nenhuma** dependência operacional; único hit restante em `datasets/provenance/generate_scaffold_split_folds.py` (histórico/provenance).

---

## 6. Referências históricas preservadas

Não reescritas (provenance arquivístico):

- `RAUL/results/**/meta.json`, `run_info.json`, logs, `console*.log`
- Artefatos DrugEx/REINVENT4 sob `*/results/**`, `*_run_meta.json`, `prepare_meta`
- MANIFEST coluna `origin` com paths `Dopamine_100_ok_*`

Ver `HISTORICAL_PATH_RECORDS.md`.

---

## 7. Ambiente

| Item | Valor |
|------|-------|
| OS | Linux 6.17.0-1033-oem (x86_64) |
| CPU | Intel Core 7 240H (16 threads; OMP/MKL/OPENBLAS/NUMEXPR = 1) |
| GPU | RTX 4050 presente; **forçada off** (`CUDA_VISIBLE_DEVICES=""`) |
| Python | `/home/cobra/Git/RLDeNovo/venv/bin/python` 3.12.3 |
| torch | 2.6.0+cu124 (`torch.cuda.is_available` true, mas não usado) |
| rdkit | 2025.09.4 |
| tianshou | 0.5.1 |
| gymnasium | 1.2.3 |
| numpy / pandas | 2.1.3 / 2.2.3 |
| `PYTHONNOUSERSITE` | 1 |
| Caches | `reproduction/cache/{matplotlib,pycache,torch}`, `reproduction/tmp` |

Preflight: `reproduction/dopamine_fold1/preflight/preflight.json`.

---

## 8. Comandos

### Ambiente (obrigatório antes de qualquer Python)

```bash
export RAUL_MI_ROOT=/home/cobra/Git/RAUL_MI
export TMPDIR="$RAUL_MI_ROOT/reproduction/tmp"
export XDG_CACHE_HOME="$RAUL_MI_ROOT/reproduction/cache"
export MPLCONFIGDIR="$RAUL_MI_ROOT/reproduction/cache/matplotlib"
export PYTHONPYCACHEPREFIX="$RAUL_MI_ROOT/reproduction/cache/pycache"
export TORCH_HOME="$RAUL_MI_ROOT/reproduction/cache/torch"
export PYTHONNOUSERSITE=1
export CUDA_VISIBLE_DEVICES=""
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export PY=/home/cobra/Git/RLDeNovo/venv/bin/python
cd "$RAUL_MI_ROOT"
```

### Retreino RAUL (Fase 6)

```bash
$PY -m RAUL.train \
  --train_csv datasets/dopamine/Dopamine_TRN_fold1.csv \
  --test_csv datasets/dopamine/Dopamine_TST_fold1.csv \
  --seed 42 --use_action_mask --max_steps 10 --max_epoch 12 \
  --hidden_sizes 512 256 --lr 0.001 --ent_coef 0.0005 --gamma 0.9 \
  --step_cost 0.1 --success_bonus 2.0 --batch_size 256 --n_test 20 \
  --step_per_epoch_mult 10 --step_per_collect_mult 5 --repeat_per_collect 4 \
  --buffer_size_mult 50 --episode_per_test_mult 1 \
  --output_dir reproduction/dopamine_fold1/retrain/raul
```

### Eval retreinado (Fase 7; sem Random)

```bash
$PY reproduction/dopamine_fold1/scripts/eval_raul_argmax_only.py \
  --run_dir reproduction/dopamine_fold1/retrain/raul \
  --test_csv datasets/dopamine/Dopamine_TST_fold1.csv \
  --checkpoint last \
  --output_dir reproduction/dopamine_fold1/retrain_eval/raul

$PY -m Greedy.evaluate \
  --test_csv datasets/dopamine/Dopamine_TST_fold1.csv \
  --max_steps 10 \
  --output_dir reproduction/dopamine_fold1/retrain_eval/greedy
```

### Geração T=1 N=32 (Fase 8)

O CLI de `stochastic_sampler` tem `--checkpoint_path` default para outro run; para forçar `last_policy.pth` retreinado:

```bash
$PY -m RAUL.generation.stochastic_sampler \
  --run_dir reproduction/dopamine_fold1/retrain/raul \
  --checkpoint_path reproduction/dopamine_fold1/retrain/raul/last_policy.pth \
  --test_csv datasets/dopamine/Dopamine_TST_fold1.csv \
  --train_csv datasets/dopamine/Dopamine_TRN_fold1.csv \
  --n_samples 32 --temperature 1.0 --seed 12345 \
  --output_dir reproduction/dopamine_fold1/generation_T1_N32
```

Métricas shared (pacote `Evaluation` de RLDeNovo — o layout `RAUL_MI/Evaluation/scripts` não exporta `-m Evaluation.shared_generation_metrics`; I/O só em RAUL_MI):

```bash
cd /home/cobra/Git/RLDeNovo
$PY -m Evaluation.shared_generation_metrics \
  --candidates_csv "$RAUL_MI_ROOT/reproduction/dopamine_fold1/generation_T1_N32/raw_candidates_T1_N32.csv" \
  --train_csv "$RAUL_MI_ROOT/datasets/dopamine/Dopamine_TRN_fold1.csv" \
  --output_dir "$RAUL_MI_ROOT/reproduction/dopamine_fold1/generation_T1_N32" \
  --output_prefix metrics_T1_N32
```

---

## 9. Duração

| Etapa | Duração |
|-------|---------|
| Retreino RAUL (12 épocas) | **11142.1 s** (~3.09 h) |
| Canônico (referência) | 11934.6 s (~3.32 h) |
| Eval RAUL ARGMAX (retreino) | ~159 s |
| Eval Greedy | ~159 s |
| Geração T=1 N=32 | 939.2 s (~15.7 min) |
| Métricas shared | ~15 s |

Artefatos de treino: `last_policy.pth`, `best_policy.pth`, `epoch_metrics.csv`, `meta.json`, `run_info.json`, `train.log`, `nohup_stdout.log` — todos presentes em `reproduction/dopamine_fold1/retrain/raul/`.

---

## 10. Esperado vs obtido

### 10.1 Checkpoint canônico (Fase 5) — já feito

| Método | Esperado | Obtido | Classe |
|--------|----------|--------|--------|
| RAUL ARGMAX | 25/40 | 25/40 | **EXACT** (lead-a-lead) |
| Greedy slot0 | 25/40 | 25/40 | **EXACT** (lead-a-lead) |

`reproduction/dopamine_fold1/checkpoint_eval/lead_compare.json`

### 10.2 Retreino (Fase 6)

| Métrica | Esperado (canônico) | Obtido | Classe |
|---------|---------------------|--------|--------|
| `epoch_metrics.csv` (13 linhas) | byte/campo a campo | idêntico | **EXACT** |
| `best_reward` | 1.724434 (desde ép. 10) | 1.724434 | **EXACT** |
| `last_policy.pth` SHA-256 | `ada41097…bedad87e` | idêntico ao canônico | **EXACT** |
| Duração | ~11935 s | 11142.1 s | wall-clock diferente (OK) |

Classificação do treino: **EXACT**.

### 10.3 Eval retreinado (Fase 7)

| Método | Esperado | Obtido | Lead-a-lead | Classe |
|--------|----------|--------|-------------|--------|
| RAUL ARGMAX (`last`) | 25/40 | 25/40 | 0 diffs / 40 | **EXACT** |
| Greedy slot0 | 25/40 | 25/40 | 0 diffs / 40 | **EXACT** |

`reproduction/dopamine_fold1/retrain_eval/lead_compare.json`

### 10.4 Geração T=1 N=32 (Fase 8)

| Métrica | Canônico | Obtido | Match |
|---------|----------|--------|-------|
| n_analogs | 40 | 40 | yes |
| total_candidates | 1280 | 1280 | yes |
| total_success | 801 | 801 | yes |
| pooled_success_rate | 0.62578125 | 0.62578125 | yes |
| analogs_with_success | 26 | 26 | yes |
| validity (mean) | 1.0 | 1.0 | yes |
| raw_candidates CSV | — | idêntico ao canônico (1280/1280) | **EXACT** |
| mean agreement argmax | 0.9563 | 0.95625 | yes |
| argmax success | 25/40 | 25/40 | yes |

Classificação: **EXACT** (não apenas “diferença estocástica esperada” — bit-a-bit nos candidatos com seed 12345 e `last_policy` idêntico).

---

## 11. Comparação lead-a-lead

Referência: `RAUL/results/dopamine_fold1/eval_results_ARGMAX.csv`.

| Par | success canônico | success obtido | n_diff_rows | Status |
|-----|------------------|----------------|-------------|--------|
| Checkpoint RAUL | 25 | 25 | 0 | EXACT |
| Checkpoint Greedy | 25 | 25 | 0 | EXACT |
| Retreino RAUL | 25 | 25 | 0 | EXACT |
| Retreino Greedy | 25 | 25 | 0 | EXACT |

Campos checados: `smiles`, `final_smiles`, `success`, `n_steps`, `final_logp`, `final_qed`, `final_tanimoto`, `final_sa`.

---

## 12. Status RAUL

| Fase | Status |
|------|--------|
| Paths portáteis | OK |
| Checkpoint eval | EXACT 25/40 |
| Retreino | EXACT (`best_reward=1.724434`, `epoch_metrics` + `last_policy` = canônico) |
| Eval retreinado | EXACT 25/40 |
| Geração T=1 N=32 | EXACT (801/1280, raw idêntico) |

---

## 13. Status Greedy

| Fase | Status |
|------|--------|
| Paths portáteis | OK |
| Checkpoint eval | EXACT 25/40 |
| Eval pós-retreino (independente de treino) | EXACT 25/40 |
| Random | **não executado** (proibido) |

---

## 14. Status documental DrugEx

- `DrugEx/REPRODUCIBILITY.md` criado/atualizado (auditoria de material para terceiro).
- Paths operacionais em `DrugEx/src/paths.py` usam nomes portáteis.
- **DrugEx não foi executado** nesta tarefa (sem FT/RL/eval novos).

---

## 15. Status documental REINVENT4

- `Reinvent4/REPRODUCIBILITY.md` criado/atualizado.
- Paths em `Reinvent4/src/paths.py` usam nomes portáteis.
- **REINVENT4 não foi executado** nesta tarefa.

---

## 16. Confirmação: DrugEx e REINVENT4 não executados

- Nenhum processo DrugEx/REINVENT durante a campanha.
- Sem artefatos novos sob `DrugEx/results/` com mtime da sessão de treino/eval/geração.
- Únicos ficheiros “recentes” em Reinvent4/DrugEx no início da tarefa: docs de REPRODUCIBILITY (documentação, não runs).

---

## 17. Confirmação: nenhuma pasta externa alterada

Comparação mtime/size de 43874 paths de RLDeNovo vs snapshot `preflight/rladenovo_mtime_before.tsv`:

- `n_changed_real` (código/dados): **0**
- Única diferença: `RLDeNovo/.git/FETCH_HEAD` (metadado git alheio à tarefa; ignorado como ruído)
- Canônicos `RAUL/results/dopamine_fold1/{epoch_metrics.csv,eval_results_ARGMAX.csv,last_policy.pth}`: mtimes originais (Ago 2026) intactos; não sobrescritos

Evidência: `validation/rladenovo_mtime_compare.json`, `validation/canonical_sha256.txt`.

Nota: métricas T=1 usaram `-m Evaluation.shared_generation_metrics` a partir do tree RLDeNovo (somente leitura de código; escrita exclusiva em `RAUL_MI/reproduction/...`).

---

## 18. Condição de sucesso — checklist

| Critério | OK? |
|----------|-----|
| Dez CSVs Dopamine com nomes novos | ✅ |
| Conteúdo CSV idêntico (hashes) | ✅ |
| RAUL e Greedy com nomes novos | ✅ |
| Reavaliação canônica 25/40 ambos | ✅ |
| Retreino RAUL protocolo idêntico | ✅ (EXACT) |
| DrugEx/REINVENT4 documentados, não executados | ✅ |
| Nenhuma escrita fora de RAUL_MI | ✅ |
| Resultados canônicos intactos | ✅ |
| MANIFEST consistente (origin histórico / destination portátil) | ✅ |

**Veredito:** tarefa **concluída com sucesso**. Reprodução classificada como **EXACT** em treino, eval lead-a-lead e geração T=1 N=32.

---

## Paths-chave

```text
reproduction/dopamine_fold1/
  preflight/
  checkpoint_eval/
  retrain/raul/          # retreino EXACT
  retrain_eval/{raul,greedy}/
  generation_T1_N32/
  validation/
  scripts/
  REPRODUCTION_REPORT.md  # este ficheiro
```
