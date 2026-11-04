# Croissant validation report

Validated on 2026-11-03 with the official MLCommons `mlcroissant` CLI,
version 1.1.1 (including its Parquet support):

```bash
python -m pip install 'mlcroissant[parquet]==1.1.1'
mlcroissant validate --jsonld croissant.json
```

The validator exited with status 0 and printed `Done.` without warnings.

Additional local data checks passed:

- Croissant version: 1.1; Responsible AI extension: 1.0.
- Declared split: `train`.
- Resource: `data/train-00000-of-00001.parquet`.
- Rows: 1,280.
- Columns: `web3`, `total_session`, `time_play_level1`,
  `total_pve_battle`, `pvp`, and `r1`.
- Parquet types match the Croissant field declarations: three `Int64` fields
  and three `Float64` fields.
- SHA-256:
  `6d5c3147d924ac406441e6782d8322dc823f2c3308884646d79e29e2a7cedf20`,
  matching the value declared in `croissant.json`.

This directory is the canonical public Hugging Face dataset layout.
