# Conda env `reinvent4`

Já existente nesta máquina. **Não** instalar no `venv/` RAUL nem no env `drugex`.

```bash
conda activate reinvent4
which reinvent
# esperado: .../miniforge3/envs/reinvent4/bin/reinvent
reinvent --version
# REINVENT 4.7.15 ...
```

Instalação do código/priors (externa ao RLDeNovo):

```
/home/cobra/Git/REINVENT4/
  priors/mol2mol_medium_similarity.prior
  reinvent/   # pacote
```

Os TOMLs em `Reinvent4/configs/` só **referenciam** esses paths absolutos; não é necessário copiar `.prior` para dentro de `RLDeNovo/Reinvent4/`.

Variáveis opcionais:

```bash
export REINVENT_INSTALL=/home/cobra/Git/REINVENT4
export REINVENT4_DEVICE=cpu          # ou cuda:0
export REINVENT_BIN=$CONDA_PREFIX/bin/reinvent
```
