from __future__ import annotations

from typing import Dict, Tuple

import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, roc_auc_score


def train_baseline(
    dataset: pd.DataFrame,
    feature_cols: list[str],
    label_col: str = "label_up",
    split_ratio: float = 0.7,
) -> Tuple[Dict[str, float], pd.DataFrame]:
    """Train a logistic regression baseline with time-based split."""
    ds = dataset.sort_values("date").reset_index(drop=True)
    split_idx = int(len(ds) * split_ratio)

    train_df = ds.iloc[:split_idx].copy()
    test_df = ds.iloc[split_idx:].copy()

    clf = LogisticRegression(max_iter=1000)
    clf.fit(train_df[feature_cols], train_df[label_col])

    train_pred = clf.predict(train_df[feature_cols])
    test_pred = clf.predict(test_df[feature_cols])
    test_prob = clf.predict_proba(test_df[feature_cols])[:, 1]

    metrics = {
        "n_train": float(len(train_df)),
        "n_test": float(len(test_df)),
        "train_accuracy": float(accuracy_score(train_df[label_col], train_pred)),
        "test_accuracy": float(accuracy_score(test_df[label_col], test_pred)),
        "test_auc": float(roc_auc_score(test_df[label_col], test_prob)),
    }

    preds = test_df[["date", "symbol", label_col]].copy()
    preds["pred_label"] = test_pred
    preds["pred_prob_up"] = test_prob

    return metrics, preds
