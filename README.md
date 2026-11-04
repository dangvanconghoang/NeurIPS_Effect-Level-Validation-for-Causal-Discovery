## Included

- `data.csv`: de-identified six-variable analytic sample (1,280 rows).
- `dataset/`: Hugging Face-style Parquet release, dataset card, and Croissant
  metadata for the same analytic sample.
- `experiment/replication/`: constraint ladder, C4, leave-one-constraint-out,
  common-support estimation, and comparison code, plus released run-level CSVs.
- `experiment/synthetic/`: known-truth simulation code and the released 4,800
  run output.
- `experiment/wow/build_cohort.py`: code for constructing the WoWAH cohorts,
  plus aggregate filter logs and metadata for the 24h, 168h, and 336h cohorts.
- Exact Python dependencies in `requirements.txt`. The tested environment used
  Python 3.13.9 and Java/JDK 25.0.1.

Results come from two software builds, because no single py-tetrad commit provides both the BOSS iteration cap and all six PAG wrappers: build A (`requirements-build-A.txt`, Python 3.12) ran PC, GRaSP and the PAG-returning algorithms; build B (`requirements.txt`, Python 3.13) ran BOSS. Use one virtual environment per build.

Tetrad's seed parameter does not make GRaSP deterministic, so the cells where it varies (telemetry C0, C1, C4, LOO-platform, LOO-measurement; WoWAH 168h C0) were repeated 20 times; see `experiment/replication/results/grasp_repeats_*.csv`. The PAG track is in `results/pag_track_estimates.csv` (`python -m experiment.replication.pag_track`).

The estimator and simulation base seed is `20260725`. Run-level CSVs include
the applicable seed columns. BOSS runs that reach the pinned Tetrad iteration
cap are retained in the denominator as `nonconverged:iteration_cap` and do not
contribute an estimate.

## Deliberately excluded

- The raw WoWAH archive and parsed caches (`wowah.rar`, `wowah_raw.pkl`).
- Avatar-level WoWAH cohorts and subsamples. Obtain the third-party source from
  its original distributor and run the cohort builder locally.
- Raw proprietary telemetry, user identifiers, event logs, timestamps, wallet
  addresses, device identifiers, and IP addresses.
- Internal notebooks, draft paper sources, archived pre-fix outputs, and local
  development files.

Do not add any excluded raw files to this directory.

## Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
java -version
```

Run commands from this directory.

## Main telemetry analyses

```bash
python -m experiment.replication.run_pipeline \
  --input data.csv --label web3rpg --isolate --task-timeout 600

python experiment/replication/estimate_common_support.py
python -m experiment.replication.compare
```

The released run-level and summary outputs are under
`experiment/replication/results/`; rerunning these commands overwrites the
corresponding generated files.

## Known-truth evaluation

```bash
python -m experiment.synthetic.run_known_truth \
  --replications 100 --n 1280 --seed 20260725
```

The released 4,800-row output is
`experiment/synthetic/results/known_truth_runs.csv`.

## WoWAH replication

The WoWAH raw crawl is not redistributed here. Download it from the source
cited in the paper, then build each cohort locally. For example:

```bash
python -m experiment.wow.build_cohort \
  --input /path/to/wowah.rar \
  --treatment-window-hours 24 \
  --output-dir experiment/wow/results/w24
```

Repeat with treatment windows `168` and `336`. The builder writes derived
avatar-level cohorts locally; `.gitignore` prevents those files and raw caches
from entering the public package.

## Data and code licensing

The replication code is released under the MIT License; see `LICENSE`. The
analytic dataset is released separately under CC BY 4.0, as declared in
`dataset/README.md` and `dataset/croissant.json`.

The canonical Hugging Face dataset package is `dataset/`. Its Croissant 1.1
metadata and Parquet resource were validated with `mlcroissant` 1.1.1; see
`dataset/VALIDATION_REPORT.md`.

