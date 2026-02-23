from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from src.models import train_baseline


def run_baseline_experiment(samples_path: str = "data/processed/samples.csv", results_dir: str = "results") -> dict:
    ds = pd.read_csv(samples_path, parse_dates=["date"])
    feature_cols = [c for c in ds.columns if c.startswith("past_ret_") or c.startswith("news_count_")]

    metrics, preds = train_baseline(ds, feature_cols=feature_cols)

    out_dir = Path(results_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    preds.to_csv(out_dir / "predictions.csv", index=False)

    metrics_path = out_dir / "metrics.json"
    metrics_path.write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
    return metrics
