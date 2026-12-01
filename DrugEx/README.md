# DrugEx baseline — C1+SA (Dopamine fold1)

Experimento **isolado** sob `DrugEx/`. Pacote autocontido sob este diretório (release RAUL_MI).

## Tarefa (igual ao poc4 RAUL)

Sucesso (sweet spot C1+SA):

`LogP ∈ [2, 3]  ∧  QED ≥ 0.75  ∧  Tanimoto(lead) ≥ 0.70  ∧  SA ≤ 4.0`

- TRN (somente leitura): `datasets/dopamine/Dopamine_TRN_fold1.csv`
- TST (somente leitura): `datasets/dopamine/Dopamine_TST_fold1.csv`
- Referência RAUL: `Evaluation/results/poc4_raul_dopamine_fold1/` (PPO = Greedy 62.5%, Random 7.5%)

## Refinamento no DrugEx?

**Não.** A documentação oficial ([CDDLeiden/DrugEx](https://github.com/CDDLeiden/DrugEx), [docs](https://cddleiden.github.io/DrugEx/docs/use.html)) descreve:

| Capacidade DrugEx | É refinamento Lameijer? |
|---|---|
| Geração *de novo* (RNN / Transformer) | Não |
| RL multiobjetivo sobre gerador | Não |
| Scaffold / fragment-constrained generation (Graph Transformer) | **Mais próximo**, mas ainda é geração condicionada a subestrutura, não edição passo-a-passo do lead |

Não há API de “refinement” iterativo tipo Lameijer-9. Este baseline usa **RNN pré-treinado (Papyrus 05.5 GRU) → fine-tune no TRN → RL com LogP/QED/SA → eval por lead no TST** (melhor candidato do pool vs cada lead). Compare com RAUL/Greedy com cautela.

## Ambiente (conda, dedicado)

```bash
conda create -n drugex python=3.10 -y
conda activate drugex
conda install -y -c conda-forge rdkit pandas numpy scikit-learn matplotlib tqdm pyyaml
pip install --index-url https://download.pytorch.org/whl/cpu torch
pip install "git+https://github.com/CDDLeiden/DrugEx.git@master"
```

- **Não** instalar nada no `venv/` do RAUL.
- Esta máquina não tem GPU NVIDIA disponível → pipeline em **CPU** (2 threads). Há monkey-patch em `src/cpu_patch.py` porque `SequenceRNN.attachToGPUs` assume CUDA.
- Notas: `env_notes/`.

## Hiperparâmetros (`config.yaml`)

Defaults de FT/RL/eval (RNN e Graph) e critérios C1+SA estão em `DrugEx/config.yaml`.
Os scripts leem esse arquivo; CLI (`--epochs`, etc.) ou env no `run_one.sh` sobrescrevem.

```bash
# editar épocas / batch / n_pool / n_per_lead / criteria...
nano config.yaml

# ou apontar outro YAML
./scripts/run_one.sh --dataset dopamine --fold 1 --protocol rnn --config config.yaml
DRUGEX_CONFIG=/tmp/meu.yaml ./scripts/run_one.sh --dataset dopamine --fold 1 --protocol graph_b
```

## Como rodar (paramétrico)

```bash
conda activate drugex
cd DrugEx

# Um fold × protocolo
./scripts/run_one.sh --dataset dopamine --fold 1 --protocol rnn      # RNN free gen
./scripts/run_one.sh --dataset dopamine --fold 1 --protocol graph_a  # Graph pretrained+Murcko
./scripts/run_one.sh --dataset dopamine --fold 1 --protocol graph_b  # Graph FT+RL+Murcko
./scripts/run_one.sh --dataset zinc --fold 3 --protocol all

# CV (folds 1..5 ou FOLDS=1,2)
./scripts/run_cv.sh --dataset dopamine --protocol rnn
FOLDS=1 ./scripts/run_cv.sh --dataset dopamine --protocol graph_b
```

Downloads Zenodo só se `.pkg`/`.vocab` faltarem (`--force` nos scripts `01*`).

Compat (sempre dopamine fold1):

```bash
./scripts/run_all.sh              # = run_one rnn
./scripts/run_graph_eval_frag.sh  # = run_one graph_a
./scripts/run_graph_ft_rl.sh      # = run_one graph_b
```

Passos manuais (hiperparâmetros vêm do `config.yaml`):

```bash
python scripts/00_prepare_data.py --dataset dopamine --fold 1
python scripts/01_download_pretrained.py
python scripts/02_preprocess.py --run-id dopamine_fold1
python scripts/03_finetune.py --run-id dopamine_fold1
python scripts/04_reinforce.py --run-id dopamine_fold1
python scripts/05_eval_tst_fold1.py --run-id dopamine_fold1
```

Resultados:
- RNN: `results/dopamine_fold1_c1sa/` (legado) ou `results/<run_id>_rnn_c1sa/`
- Graph A: `results/<run_id>_graph_pretrained_fragcond_murcko/`
- Graph B: `results/<run_id>_graph_rl_fragcond_murcko/`

Smoke rápido (env sobrescreve o YAML só nesses campos):

```bash
FT_EPOCHS=3 RL_EPOCHS=3 N_POOL=64 ./scripts/run_one.sh --dataset dopamine --fold 1 --protocol rnn
```

Similaridade no Graph: **condicionamento a scaffold/fragmento** (API stock `generate(input_frags=...)`), não Tan no reward do RL. Treino Graph usa pares BRICS; eval usa Murcko por lead.

## Layout

```
DrugEx/
  README.md
  PLAN.md
  env_notes/
  src/                 # scoring C1+SA, env RL, patch CPU
  scripts/             # prepare → download → preprocess → FT → RL → eval
  data/                # cópias/encoded (gerados)
  pretrained/          # Papyrus RNN-GRU (download)
  models/              # checkpoints FT/RL
  results/             # relatório final
```

## Limitações honestas

1. DrugEx = gerativo/RL *de novo*; RAUL = refinamento mascarado sobre sucessores Lameijer.
2. No treino RL, Tanimoto vs lead **não** entra (não há lead de episódio); entra só na eval.
3. Sem GPU, Graph Transformer scaffold-based ficou de fora (seria o análogo “mais próximo” de condicionar ao lead).
4. Pool finito (`--n-pool`); taxa C1+SA depende do orçamento de amostragem.
5. Comparação numérica com 62.5% RAUL/Greedy **não** é apple-to-apple.
