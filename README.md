# ashare-alpha-pipeline

A-share event-driven alpha research workflow: ingest → align → feature engineering → dataset build → train → evaluate → backtest → report.

## Quickstart
```bash
conda env create -f environment.yml
conda activate ashare-alpha-pipeline
python scripts/run_pipeline.py
python scripts/run_experiments.py
python scripts/make_report.py

python scripts/run_pipeline.py
python scripts/run_experiments.py
python scripts/make_report.py
Repo Structure
src/: data / features / models / training / eval / backtest

scripts/: runnable entrypoints

configs/: experiment configs (YAML)

results/: metrics tables

reports/: generated reports

Leakage Control
event → effective trade date alignment

numeric features shifted to avoid look-ahead

time-based split (no shuffle)

Roadmap
 baseline: text-only / numeric-only

 fusion: text + tabular

 temporal: K-day sequence modeling

 backtest: costs + turnover constraints

 report: one-page HTML summary
