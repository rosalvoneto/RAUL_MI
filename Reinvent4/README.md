# REINVENT4 baseline — C1+SA (Dopamine fold1)

Experimento **isolado** sob `Reinvent4/`. Pacote autocontido sob este diretório (release RAUL_MI).

Usa a instalação já existente em `/home/cobra/Git/REINVENT4` (priors) e o conda **`reinvent4`**.

## Tarefa (igual ao poc4 RAUL / DrugEx)

Sucesso (sweet spot C1+SA):

`LogP ∈ [2, 3]  ∧  QED ≥ 0.75  ∧  Tanimoto(lead) ≥ 0.70  ∧  SA ≤ 4.0`

- TRN/TST (só leitura): `datasets/dopamine/Dopamine_{TRN,TST}_foldN.csv` (histórico: `Dopamine_100_ok_*`)
- Protocolo: **Mol2Mol** (análogos condicionados) → RL LogP+QED+SA → eval C1+SA por lead

## Ambiente

```bash
conda activate reinvent4
# CLI deve existir:
reinvent --version
# Prior (não copiado para cá):
ls /home/cobra/Git/REINVENT4/priors/mol2mol_medium_similarity.prior
```

Opcional: `export REINVENT_INSTALL=/home/cobra/Git/REINVENT4`

## Smoke (recomendado primeiro)

```bash
conda activate reinvent4
cd Reinvent4
```

Knobs: 8 seeds × `batch_size=2` → 16 sequências/step; 2 steps RL; 4 amostras/lead.

## Fold1 completo (ainda conservador)

```bash
conda activate reinvent4
cd Reinvent4
N_SEEDS=16 BATCH_SIZE=2 MAX_STEPS=50 ./scripts/run_one.sh --dataset dopamine --fold 1
```

Passos manuais:

```bash
python scripts/00_prepare_data.py --dataset dopamine --fold 1 --n-seeds 16
python scripts/01_write_configs.py --run-id dopamine_fold1 --batch-size 2 --max-steps 50
python scripts/02_reinforce.py --run-id dopamine_fold1
python scripts/03_eval_tst.py --run-id dopamine_fold1
```

Resultados: `results/<run_id>/` (ex.: `results/dopamine_fold1/`, mesmo padrão do RAUL)

## Figura SI — curvas de RL (CLI genérico)

O script não depende de `src/` — copie `scripts/04_plot_rl_curves.py` para outro projeto REINVENT4.

```bash
conda activate reinvent4   # ou qualquer env com matplotlib
cd Reinvent4
python scripts/04_plot_rl_curves.py \
  --log logs/dopamine_fold1_train.log \
  --out results/dopamine_fold1/rl_training_curves.png \
  --title "Mol2Mol RL — Dopamine fold1"
```

Fallback se o log não tiver as linhas `Score: … Step:`:

```bash
python scripts/04_plot_rl_curves.py \
  --csv results/dopamine_fold1/train_1.csv \
  --out results/dopamine_fold1/rl_training_curves.png
```

Gera também `rl_training_curves.csv` (série por step). `--no-nll` omite o eixo do Agent NLL.


## Layout

```
Reinvent4/
  README.md  PLAN.md
  env_notes/
  src/                 # paths, C1+SA, templates TOML
  scripts/             # prepare → configs → RL → eval
  configs/             # TOMLs gerados (apontam para priors externos)
  data/raw/            # .smi exportados
  models/              # .chkpt + run_meta.json
  results/             # eval C1+SA
  logs/
```

## Memória (por que não usar N=64 × batch=16)

Mol2Mol multiplica `smiles_file × batch_size` a cada step. Em testes anteriores: 64×16 ≈ 27 GiB peak. Este baseline usa N_seeds pequeno e `batch_size=2`.

## O que isto NÃO é

Não é refinamento iterativo tipo Lameijer/RAUL. É geração Mol2Mol + filtro/score C1+SA.
