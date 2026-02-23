from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
from sklearn.linear_model import LogisticRegression

from src.models import (
    time_split,
    train_baseline,
    train_finbert_text_classifier,
    train_fusion_model,
)


def run_baseline_experiment(samples_path: str = "data/processed/samples.csv", results_dir: str = "results") -> dict:
    ds = pd.read_csv(samples_path, parse_dates=["date"])
    feature_cols = [c for c in ds.columns if c.startswith("past_ret_") or c.startswith("vol_") or c.startswith("news_count_")]

    metrics, preds = train_baseline(ds, feature_cols=feature_cols)

    out_dir = Path(results_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    preds.to_csv(out_dir / "predictions_baseline.csv", index=False)
    (out_dir / "metrics_baseline.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
    return metrics


def run_finbert_fusion_experiment(
    samples_path: str = "data/processed/samples.csv",
    results_dir: str = "results",
    model_name: str = "bert-base-chinese",
    epochs: int = 1,
    batch_size: int = 8,
    lr: float = 2e-5,
    split_ratio: float = 0.7,
) -> dict:
    ds = pd.read_csv(samples_path, parse_dates=["date"])
    quant_cols = [c for c in ds.columns if c.startswith("past_ret_") or c.startswith("vol_") or c.startswith("news_count_")]

    text_metrics, text_preds, ds_with_text_prob = train_finbert_text_classifier(
        ds,
        model_name=model_name,
        epochs=epochs,
        batch_size=batch_size,
        lr=lr,
        split_ratio=split_ratio,
    )

    split = time_split(ds_with_text_prob, split_ratio=split_ratio)
    fusion_features = quant_cols + ["text_prob_up"]
    fusion_metrics, fusion_preds = train_fusion_model(split.train_df, split.test_df, feature_cols=fusion_features)

    out_dir = Path(results_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    text_preds.to_csv(out_dir / "predictions_finbert_text.csv", index=False)
    fusion_preds.to_csv(out_dir / "predictions_fusion.csv", index=False)

    (out_dir / "metrics_finbert_text.json").write_text(
        json.dumps(text_metrics, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (out_dir / "metrics_fusion.json").write_text(json.dumps(fusion_metrics, ensure_ascii=False, indent=2), encoding="utf-8")

    return {"text": text_metrics, "fusion": fusion_metrics}


def generate_tomorrow_plan(
    samples_path: str = "data/processed/samples.csv",
    inference_path: str = "data/processed/inference_features.csv",
    output_path: str = "results/tomorrow_plan.csv",
) -> pd.DataFrame:
    """Train on labeled history and output next-day trading probabilities for each symbol."""
    ds = pd.read_csv(samples_path, parse_dates=["date"], dtype={"symbol": str})
    inf = pd.read_csv(inference_path, parse_dates=["date"], dtype={"symbol": str})

    quant_cols = [c for c in ds.columns if c.startswith("past_ret_") or c.startswith("vol_") or c.startswith("news_count_")]

    clf = LogisticRegression(max_iter=1000)
    clf.fit(ds[quant_cols], ds["label_up"])

    pred_prob = clf.predict_proba(inf[quant_cols])[:, 1]
    pred_label = (pred_prob >= 0.5).astype(int)

    out = inf[["date", "symbol", "exchange", "close"] + quant_cols].copy()
    out["symbol"] = out["symbol"].astype(str).str.zfill(6)
    out["pred_prob_up_t1"] = pred_prob
    out["pred_label_up_t1"] = pred_label
    out["edge"] = out["pred_prob_up_t1"] - 0.5

    def _action(p: float) -> str:
        if p >= 0.6:
            return "BUY_AT_OPEN"
        if p <= 0.4:
            return "AVOID_OR_HEDGE"
        return "HOLD_OR_SMALL_POSITION"

    out["action"] = out["pred_prob_up_t1"].map(_action)
    out["weight"] = out["edge"].clip(lower=0)
    wsum = out["weight"].sum()
    out["weight"] = out["weight"] / wsum if wsum > 0 else 0.0

    p = Path(output_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(p, index=False)
    return out
