from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Tuple

import numpy as np
import pandas as pd
import torch
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, roc_auc_score
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModelForSequenceClassification, AutoTokenizer


@dataclass
class SplitData:
    train_df: pd.DataFrame
    test_df: pd.DataFrame


def time_split(dataset: pd.DataFrame, split_ratio: float = 0.7) -> SplitData:
    ds = dataset.sort_values("date").reset_index(drop=True)
    split_idx = int(len(ds) * split_ratio)
    return SplitData(train_df=ds.iloc[:split_idx].copy(), test_df=ds.iloc[split_idx:].copy())


def _calc_metrics(y_true: np.ndarray, y_pred: np.ndarray, y_prob: np.ndarray) -> Dict[str, float]:
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "auc": float(roc_auc_score(y_true, y_prob)) if len(np.unique(y_true)) > 1 else 0.5,
    }


def train_baseline(
    dataset: pd.DataFrame,
    feature_cols: list[str],
    label_col: str = "label_up",
    split_ratio: float = 0.7,
) -> Tuple[Dict[str, float], pd.DataFrame]:
    split = time_split(dataset, split_ratio=split_ratio)
    train_df, test_df = split.train_df, split.test_df

    clf = LogisticRegression(max_iter=1000)
    clf.fit(train_df[feature_cols], train_df[label_col])

    train_pred = clf.predict(train_df[feature_cols])
    test_pred = clf.predict(test_df[feature_cols])
    train_prob = clf.predict_proba(train_df[feature_cols])[:, 1]
    test_prob = clf.predict_proba(test_df[feature_cols])[:, 1]

    train_metrics = _calc_metrics(train_df[label_col].to_numpy(), train_pred, train_prob)
    test_metrics = _calc_metrics(test_df[label_col].to_numpy(), test_pred, test_prob)

    metrics = {
        "n_train": float(len(train_df)),
        "n_test": float(len(test_df)),
        "train_accuracy": train_metrics["accuracy"],
        "test_accuracy": test_metrics["accuracy"],
        "test_auc": test_metrics["auc"],
    }

    preds = test_df[["date", "symbol", label_col]].copy()
    preds["pred_label"] = test_pred
    preds["pred_prob_up"] = test_prob
    return metrics, preds


class TextClsDataset(Dataset):
    def __init__(self, encodings: dict[str, torch.Tensor], labels: np.ndarray):
        self.encodings = encodings
        self.labels = labels

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        item = {k: v[idx] for k, v in self.encodings.items()}
        item["labels"] = torch.tensor(self.labels[idx], dtype=torch.long)
        return item


def train_finbert_text_classifier(
    dataset: pd.DataFrame,
    text_col: str = "text_input",
    label_col: str = "label_up",
    split_ratio: float = 0.7,
    model_name: str = "bert-base-chinese",
    epochs: int = 1,
    batch_size: int = 8,
    lr: float = 2e-5,
    max_length: int = 128,
) -> Tuple[Dict[str, float], pd.DataFrame, pd.DataFrame]:
    """Fine-tune Chinese BERT as FinBERT-style text classifier and return text probs.

    If model download is unavailable, fallback to TF-IDF + logistic regression to keep pipeline runnable.
    """
    split = time_split(dataset, split_ratio=split_ratio)
    train_df, test_df = split.train_df, split.test_df

    train_texts = train_df[text_col].fillna("无相关新闻").astype(str).tolist()
    test_texts = test_df[text_col].fillna("无相关新闻").astype(str).tolist()
    y_train = train_df[label_col].astype(int).to_numpy()
    y_test = test_df[label_col].astype(int).to_numpy()

    used_model_name = model_name
    try:
        tokenizer = AutoTokenizer.from_pretrained(model_name)
        model = AutoModelForSequenceClassification.from_pretrained(model_name, num_labels=2)
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model.to(device)

        train_enc = tokenizer(train_texts, truncation=True, padding=True, max_length=max_length, return_tensors="pt")
        test_enc = tokenizer(test_texts, truncation=True, padding=True, max_length=max_length, return_tensors="pt")

        train_ds = TextClsDataset(train_enc, y_train)
        train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)

        optimizer = torch.optim.AdamW(model.parameters(), lr=lr)

        model.train()
        for _ in range(epochs):
            for batch in train_loader:
                batch = {k: v.to(device) for k, v in batch.items()}
                out = model(**batch)
                loss = out.loss
                loss.backward()
                optimizer.step()
                optimizer.zero_grad()

        def infer_probs(encodings: dict[str, torch.Tensor]) -> np.ndarray:
            model.eval()
            probs: list[np.ndarray] = []
            with torch.no_grad():
                n = encodings["input_ids"].shape[0]
                for i in range(0, n, batch_size):
                    sl = slice(i, min(i + batch_size, n))
                    batch = {k: v[sl].to(device) for k, v in encodings.items()}
                    logits = model(**batch).logits
                    p = torch.softmax(logits, dim=-1)[:, 1].detach().cpu().numpy()
                    probs.append(p)
            return np.concatenate(probs)

        train_prob = infer_probs(train_enc)
        test_prob = infer_probs(test_enc)

    except Exception:
        vec = TfidfVectorizer(max_features=2000, ngram_range=(1, 2))
        x_train = vec.fit_transform(train_texts)
        x_test = vec.transform(test_texts)
        clf = LogisticRegression(max_iter=1000)
        clf.fit(x_train, y_train)
        train_prob = clf.predict_proba(x_train)[:, 1]
        test_prob = clf.predict_proba(x_test)[:, 1]
        used_model_name = f"{model_name} (fallback=tfidf_logreg)"

    train_pred = (train_prob >= 0.5).astype(int)
    test_pred = (test_prob >= 0.5).astype(int)

    train_metrics = _calc_metrics(y_train, train_pred, train_prob)
    test_metrics = _calc_metrics(y_test, test_pred, test_prob)

    metrics = {
        "n_train": float(len(train_df)),
        "n_test": float(len(test_df)),
        "train_accuracy": train_metrics["accuracy"],
        "test_accuracy": test_metrics["accuracy"],
        "test_auc": test_metrics["auc"],
        "model_name": used_model_name,
        "epochs": float(epochs),
    }

    train_with_prob = train_df.copy()
    test_with_prob = test_df.copy()
    train_with_prob["text_prob_up"] = train_prob
    test_with_prob["text_prob_up"] = test_prob

    preds = test_df[["date", "symbol", label_col]].copy()
    preds["pred_label"] = test_pred
    preds["pred_prob_up"] = test_prob

    return metrics, preds, pd.concat([train_with_prob, test_with_prob], axis=0).sort_values("date").reset_index(drop=True)


def train_fusion_model(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    feature_cols: list[str],
    label_col: str = "label_up",
) -> Tuple[Dict[str, float], pd.DataFrame]:
    clf = LogisticRegression(max_iter=1000)
    clf.fit(train_df[feature_cols], train_df[label_col])

    test_prob = clf.predict_proba(test_df[feature_cols])[:, 1]
    test_pred = (test_prob >= 0.5).astype(int)
    m = _calc_metrics(test_df[label_col].to_numpy(), test_pred, test_prob)

    metrics = {
        "n_train": float(len(train_df)),
        "n_test": float(len(test_df)),
        "test_accuracy": m["accuracy"],
        "test_auc": m["auc"],
    }

    preds = test_df[["date", "symbol", label_col]].copy()
    preds["pred_label"] = test_pred
    preds["pred_prob_up"] = test_prob
    return metrics, preds
