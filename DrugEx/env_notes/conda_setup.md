# Conda env `drugex`

Isolado do `venv/` RAUL/Tianshou.

```bash
conda create -n drugex python=3.10 -y
conda activate drugex
conda install -y -c conda-forge rdkit pandas numpy scikit-learn matplotlib tqdm pyyaml
pip install --index-url https://download.pytorch.org/whl/cpu torch
pip install "git+https://github.com/CDDLeiden/DrugEx.git@master"
```

Verificação:

```bash
python -c "import drugex, torch; from rdkit import Chem; print(drugex.__version__, torch.__version__, torch.cuda.is_available())"
```

Versões observadas neste setup (2026-08-05):

- drugex 3.4.8 (git master @ bf61ce7…)
- torch: preferir CUDA, ex. `pip install --index-url https://download.pytorch.org/whl/cu124 torch`
- **numpy<2** obrigatório para Graph (`np.compat` no DrugEx): `pip install 'numpy<2'`
- rdkit via conda-forge
- RNN em CPU: `src/cpu_patch.py`; Graph usa `DEFAULT_DEVICE=cuda` quando disponível

Pretrained:
- RNN-GRU: Zenodo [10.5281/zenodo.7550792](https://doi.org/10.5281/zenodo.7550792)
- Graph Transformer: Zenodo [10.5281/zenodo.7085421](https://doi.org/10.5281/zenodo.7085421) → `pretrained/graph/`
