from __future__ import annotations

from collections import defaultdict, deque

import pandas as pd


def _build_text_feature(
    prices: pd.DataFrame,
    news: pd.DataFrame,
    news_lookback_days: int,
) -> pd.Series:
    """Build rolling text feature from past N calendar days for each symbol."""
    nw = news.copy()
    nw["date"] = pd.to_datetime(nw["published_at"]).dt.normalize()
    nw["text"] = (nw["title"].fillna("") + "。" + nw["content"].fillna(""))

    grouped = nw.groupby(["symbol", "date"])["text"].apply(lambda x: " ".join(x.tolist())).reset_index()

    text_map: dict[str, dict[pd.Timestamp, str]] = defaultdict(dict)
    for row in grouped.itertuples(index=False):
        text_map[row.symbol][row.date] = row.text

    out_text: list[str] = []
    for _, sub in prices.groupby("symbol", sort=False):
        window: deque[tuple[pd.Timestamp, str]] = deque()
        joined_map = text_map.get(sub["symbol"].iloc[0], {})

        for d in sub["date"]:
            while window and (d - window[0][0]).days >= news_lookback_days:
                window.popleft()

            daily = joined_map.get(d)
            if daily:
                window.append((d, daily))

            out_text.append(" ".join([x[1] for x in window]) if window else "无相关新闻")

    return pd.Series(out_text, index=prices.index)


def _build_feature_frame(prices: pd.DataFrame, news: pd.DataFrame, k: int, news_lookback_days: int) -> pd.DataFrame:
    px = prices.copy()
    px["symbol"] = px["symbol"].astype(str).str.zfill(6)
    px["date"] = pd.to_datetime(px["date"])
    px = px.sort_values(["symbol", "date"]).reset_index(drop=True)

    nw = news.copy()
    nw["symbol"] = nw["symbol"].astype(str).str.zfill(6)
    nw["date"] = pd.to_datetime(nw["published_at"]).dt.normalize()
    news_daily = nw.groupby(["symbol", "date"], as_index=False).size().rename(columns={"size": "news_count"})

    ds = px.merge(news_daily, on=["symbol", "date"], how="left")
    ds["news_count"] = ds["news_count"].fillna(0)

    by_sym = ds.groupby("symbol", group_keys=False)
    ds[f"past_ret_{k}"] = by_sym["close"].pct_change(periods=k)
    ds[f"vol_{k}"] = by_sym["close"].pct_change().rolling(window=k, min_periods=k).std().reset_index(level=0, drop=True)
    ds[f"news_count_{k}"] = by_sym["news_count"].rolling(window=k, min_periods=1).sum().reset_index(level=0, drop=True)
    ds["text_input"] = _build_text_feature(ds[["symbol", "date"]].copy(), nw, news_lookback_days=news_lookback_days)
    return ds


def build_samples(
    prices: pd.DataFrame,
    news: pd.DataFrame,
    k: int = 3,
    h: int = 1,
    news_lookback_days: int = 3,
) -> pd.DataFrame:
    """Build labeled symbol-aware quant + text dataset for T+h prediction."""
    ds = _build_feature_frame(prices, news, k=k, news_lookback_days=news_lookback_days)

    by_sym = ds.groupby("symbol", group_keys=False)
    ds[f"future_ret_{h}"] = by_sym["close"].shift(-h) / ds["close"] - 1
    ds["label_up"] = (ds[f"future_ret_{h}"] > 0).astype(int)

    keep_cols = [
        "date",
        "symbol",
        "exchange",
        "close",
        f"past_ret_{k}",
        f"vol_{k}",
        f"news_count_{k}",
        "text_input",
        f"future_ret_{h}",
        "label_up",
    ]
    return ds[keep_cols].dropna().reset_index(drop=True)


def build_inference_features(
    prices: pd.DataFrame,
    news: pd.DataFrame,
    k: int = 3,
    news_lookback_days: int = 3,
) -> pd.DataFrame:
    """Build latest available per-symbol features for next-trading-day inference."""
    ds = _build_feature_frame(prices, news, k=k, news_lookback_days=news_lookback_days)
    keep_cols = [
        "date",
        "symbol",
        "exchange",
        "close",
        f"past_ret_{k}",
        f"vol_{k}",
        f"news_count_{k}",
        "text_input",
    ]
    ds = ds[keep_cols].dropna().reset_index(drop=True)
    latest = ds.sort_values(["symbol", "date"]).groupby("symbol", as_index=False).tail(1).reset_index(drop=True)
    return latest
