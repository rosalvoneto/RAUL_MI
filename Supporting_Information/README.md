# Supporting Information package — RAUL

**Purpose.** Consolidated supplementary materials for the manuscript *RAUL: Reinforcement Learning Approach for Evolutionary Updates Led by Physicochemical Rules for Molecular Refinement* (authors: Rosalvo F. de Oliveira Neto and Edilson B. Alencar Filho). This package accompanies the main text with benchmark construction details, documented configurations, fold-1 training diagnostics for DrugEx and REINVENT4, and machine-readable sources for the SI figures.

**Final document delivery (use these):**

| Format | Path |
|--------|------|
| DOCX | `RAUL_Supporting_Information_v20260925.docx` |
| PDF | `RAUL_Supporting_Information_v20260925.pdf` |

An earlier render (`RAUL_Supporting_Information.docx` / `.pdf`) is retained without modification (add-only rule). It differs only by an internal cross-reference typo (“Section S7” instead of “Section S6”). Prefer the `v20260925` pair for submission.

Internal working extracts live under `_work_extract/` and are **not** intended for journal submission.

---

## Folder map

| Folder | Description |
|--------|-------------|
| `configs/REINVENT4/original/` | Unmodified copies of TOML files used for documented fold-1 train/sampling runs (`zinc_fold1`, `dopamine_fold1`). Absolute paths point to the author machine. Software: **REINVENT 4.7.15**. |
| `configs/REINVENT4/adapted_portable/` | **Adapted examples only.** Same scientific parameters; absolute paths replaced by placeholders `<RLDeNovo_ROOT>` and `<REINVENT4_INSTALL>`. Not original run artifacts. |
| `configs/DrugEx/` | Copy of the main Murcko graph protocol YAML (`config.yaml`; alias `config_graph_murcko_main_protocol.yaml`). Matches the 20 FT / 30 RL main CV protocol. |
| `figures/DrugEx/` | High-resolution PNG curves for Figures S1–S2. |
| `figures/REINVENT4/` | PNG + SVG + PDF curves for Figures S3–S4. |
| `training_logs/DrugEx/` | TSV/CSV series underlying Figures S1–S2. |
| `training_logs/REINVENT4/` | CSV series and original train logs for Figures S3–S4. |
| `data/` | Benzene-scaffold training selections (Table S3) and aggregate RAUL–Greedy–Random lead-level counts. |
| `scripts/` | Existing plotting scripts used to produce the diagnostic figures (paths inside scripts may need local adjustment). |
| `environment/` | Dependency notes where already documented in the project. |
| `sources_used/` | Copies of the DOCX sources consulted while building this package (provenance only). |

---

## Figure / table ↔ source correspondence

| SI item | Package file(s) | Upstream source |
|---------|-----------------|-----------------|
| Tables S1–S3 | SI document; `data/TableS3_benzene_scaffold_training_selections.csv` | `SupportingInformation.pdf` via `RAUL_Supporting_Information_Draft.docx` |
| Tables S4–S6 | SI document | Manuscript Rev_v7 + approved baseline SI texts |
| Figure S1 | `figures/DrugEx/Fig_DrugEx_GraphB_zinc_fold1_Murcko_20FT_30RL.png`; `training_logs/DrugEx/zinc_fold1_graph_{FT,RL}_fit.tsv` | `SI_DrugEx_training_diagnostics_ZINC_Dopamine.docx` |
| Figure S2 | `figures/DrugEx/Fig_DrugEx_GraphB_dopamine_fold1_Murcko_20FT_30RL.png`; `training_logs/DrugEx/dopamine_fold1_graph_{FT,RL}_fit.tsv` | Same consolidated DrugEx SI |
| Figure S3 | `figures/REINVENT4/FigSx_REINVENT4_zinc_fold1_training.{png,svg,pdf}`; `training_logs/REINVENT4/FigSx_…csv` + `zinc_fold1_train.log` | `SI_REINVENT4_training_diagnostics_ZINC_Dopamine.docx` |
| Figure S4 | `figures/REINVENT4/FigSy_REINVENT4_dopamine_fold1_training.{png,svg,pdf}`; `training_logs/REINVENT4/FigSy_…csv` + `dopamine_fold1_train.log` | Same REINVENT4 SI |
| Table S7 | SI document | This package layout |

**DrugEx source choice.** `SI_DrugEx_training_diagnostics_Dopamine.docx` contains **Dopamine only**. The approved consolidated file `SI_DrugEx_training_diagnostics_ZINC_Dopamine.docx` contains **ZINC Small + Dopamine**. The consolidated file was used for the SI text and figures; the Dopamine-only file was inspected and not duplicated as a separate section.

---

## Original vs adapted configuration

- **Original:** `configs/REINVENT4/original/*.toml` and `configs/DrugEx/config.yaml` — byte-for-byte copies of files used in the project for the documented protocols (REINVENT4 fold-1 train/eval; DrugEx main graph Murcko YAML).
- **Adapted:** `configs/REINVENT4/adapted_portable/*_adapted_portable.toml` — path placeholders only; headers state that they are not original run configs.
- **RAUL:** No executable YAML matching the manuscript-reported hyperparameters ([512, 256], Adam 1e−3, entropy 5e−4, max_epoch 12, seed 42) was packaged. Table S4 records manuscript values. See `AUTHOR_NOTES.md`.

---

## How to use / path adjustments

1. Read the final DOCX/PDF above for the narrative SI.
2. To inspect REINVENT4 settings as run: open `configs/REINVENT4/original/`.
3. To reuse configs elsewhere: start from `adapted_portable/`, replace `<RLDeNovo_ROOT>` and `<REINVENT4_INSTALL>`, and ensure seed SMILES / checkpoint paths exist. **Do not treat adapted files as the historical run record.**
4. DrugEx: `configs/DrugEx/config.yaml` is the main protocol. Scripts under `scripts/` expect the original repository layout; adjust import/data paths if run outside the clone.
5. REINVENT4 prior file `mol2mol_medium_similarity.prior` is **not** redistributed here (external install).

**Verified locally (no training executed):** TOML files parse with Python `tomllib`; DrugEx YAML contains the expected `graph.finetune.epochs: 20` and `graph.reinforce.epochs: 30` keys. LibreOffice rendered the PDF (9 pages).

---

## Reproducibility limitations

- Fold-1 diagnostics only; other CV folds are not plotted here.
- Training curves are **not** claims of global convergence or held-out success.
- Full TRN/TST molecule manifests are not packaged (manuscript Data Availability).
- Per-lead RAUL–Greedy identity matrices are not packaged (only aggregate counts in `data/table_argmax_ppo_vs_greedy_random.csv`).
- Original TOML absolute paths are machine-specific.
- Checkpoints and full environments are intentionally omitted.
- Root project `config.yaml` for RAUL was **not** copied because its hyperparameters disagree with the manuscript table; inventing a matching file would violate the no-invention rule.

---

## Manifest and author notes

- `MANIFEST.csv` — relative path, description, source, dataset/fold, condition, SHA-256 of the packaged file.
- `AUTHOR_NOTES.md` — **internal**, not for journal submission.
