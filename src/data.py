from __future__ import annotations

import pandas as pd


def build_samples(prices: pd.DataFrame, news: pd.DataFrame, k: int = 1, h: int = 5) -> pd.DataFrame:
    """Build symbol-aware samples with simple price and news features."""
    px = prices.copy()
    px["date"] = pd.to_datetime(px["date"])
    px = px.sort_values(["symbol", "date"]).reset_index(drop=True)

    nw = news.copy()
    nw["date"] = pd.to_datetime(nw["published_at"]).dt.normalize()
    news_daily = nw.groupby(["symbol", "date"], as_index=False).size().rename(columns={"size": "news_count"})

    ds = px.merge(news_daily, on=["symbol", "date"], how="left")
    ds["news_count"] = ds["news_count"].fillna(0)

    by_sym = ds.groupby("symbol", group_keys=False)
    ds[f"past_ret_{k}"] = by_sym["close"].pct_change(periods=k)
    ds[f"news_count_{k}"] = by_sym["news_count"].rolling(window=k, min_periods=1).sum().reset_index(level=0, drop=True)
    ds[f"future_ret_{h}"] = by_sym["close"].shift(-h) / ds["close"] - 1
    ds["label_up"] = (ds[f"future_ret_{h}"] > 0).astype(int)

    keep_cols = [
        "date",
        "symbol",
        "exchange",
        "close",
        f"past_ret_{k}",
        f"news_count_{k}",
        f"future_ret_{h}",
        "label_up",
    ]
    out = ds[keep_cols].dropna().reset_index(drop=True)
    return out
