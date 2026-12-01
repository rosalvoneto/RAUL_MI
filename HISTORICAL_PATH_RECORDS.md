# Historical path records

Files under `*/results/**/meta.json`, `*/results/**/run_info.json`, `*/models/*_run_meta.json`, generation `summary_*.json`, and training `*.log` / `console*.log` retain absolute paths from the original `/home/cobra/Git/RLDeNovo` environment. They are archival provenance, not runtime config.

Runtime paths were updated only in:
- `RAUL/*.py`, `Greedy/*.py`
- `DrugEx/src/paths.py`, `Reinvent4/src/paths.py`
- `Reinvent4/configs/*.{toml,json}`
- `Evaluation/scripts/*`
- dataset layout: `datasets/zinc_small`, `datasets/dopamine`

## Dopamine CSV naming (portable package)

Historical filename (as used in the original RLDeNovo runs and preserved in
`meta.json` / `run_info.json` / logs / prepare_meta):

```text
Dopamine_100_ok_{TRN,TST}_foldN.csv
```

Historical absolute / relative locations commonly recorded:

```text
dataset/CV-5_Dopamine-ScaffoldSplit-v2/Dopamine_100_ok_{TRN,TST}_foldN.csv
/home/cobra/Git/RLDeNovo/dataset/CV-5_Dopamine-ScaffoldSplit-v2/...
```

Portable name inside this package (content-identical; SHA-256 unchanged):

```text
datasets/dopamine/Dopamine_{TRN,TST}_foldN.csv
```

Do **not** rewrite historical provenance files to the new names. Map historical
records to the portable files via this document and `MANIFEST.csv`
(`origin` keeps the historical path; `destination` uses the portable name).
