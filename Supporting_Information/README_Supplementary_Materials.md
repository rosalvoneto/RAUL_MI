# RAUL supplementary package guide

This guide replaces the file inventory formerly included as Table S7 in the supplementary PDF. It describes the package identified in the source document; the accompanying directories were not supplied for independent inspection during this editorial revision. It does not replace an existing package README.

## File inventory

| Location | Contents | Role |
|---|---|---|
| configs/REINVENT4/original/ | zinc_fold1 and dopamine_fold1 train/eval .toml | Original run configs (paths absolute to author machine) |
| configs/REINVENT4/adapted_portable/ | Same parameters; placeholder paths | Adapted examples only |
| configs/DrugEx/ | config.yaml main Murcko graph protocol | Original main-protocol YAML |
| figures/ | PNG (DrugEx, REINVENT4); SVG/PDF (REINVENT4) | Publication-resolution figures |
| training_logs/ | TSV/CSV/log series for Figures S1–S4 | Numerical sources of curves |
| data/ | Benzene selections; RAUL–Greedy aggregate table | Supporting tables |
| scripts/ | Existing plotting scripts used for the curves | Figure reproduction aids |
| environment/ | Dependency notes / requirements where available | Environment documentation |

## Usage and provenance

Use original configurations as records of the reported runs. Portable examples change paths only and must remain clearly distinguished from original configurations. Consult the existing MANIFEST.csv for per-file provenance and hashes. Availability of the listed files must be checked in the actual accompanying package before submission.

## Figure mapping

- Figure S1: DrugEx ZINC Small fold 1; zinc_fold1_graph_FT_fit.tsv and zinc_fold1_graph_RL_fit.tsv.
- Figure S2: DrugEx Dopamine fold 1; dopamine_fold1_graph_FT_fit.tsv and dopamine_fold1_graph_RL_fit.tsv.
- Figure S3: REINVENT4 ZINC Small fold 1; zinc_fold1_train.log and zinc_fold1_train.toml.
- Figure S4: REINVENT4 Dopamine fold 1; dopamine_fold1_train.log and dopamine_fold1_train.toml.

DrugEx numerical series are under training_logs/DrugEx/; REINVENT4 logs are under training_logs/REINVENT4/ and original TOML configurations under configs/REINVENT4/original/.

## Editorial revision

The revised DOCX/PDF preserves six scientific tables, the supplied SMILES and four original figures. It removes internal compilation notes and repeated protocol descriptions, corrects the uniqueness denominator and records PPO clip epsilon = 0.2 (Tianshou 0.5.1 default; not overridden), based on the author's supplied implementation evidence. No experiments were rerun. Original source files were not modified.
