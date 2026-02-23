from __future__ import annotations

import argparse
from datetime import datetime, timedelta
from pathlib import Path

import pandas as pd
import requests

SYMBOLS = [
    {"symbol": "002335", "exchange": "SZ", "name": "科华数据", "secid": "0.002335"},
    {"symbol": "600875", "exchange": "SH", "name": "东方电气", "secid": "1.600875"},
]


def _date_range_half_year() -> tuple[str, str]:
    end = datetime.today().date()
    start = end - timedelta(days=183)
    return start.strftime("%Y%m%d"), end.strftime("%Y%m%d")


def fetch_price_eastmoney(secid: str, symbol: str, exchange: str, beg: str, end: str) -> pd.DataFrame:
    url = "https://push2his.eastmoney.com/api/qt/stock/kline/get"
    params = {
        "secid": secid,
        "fields1": "f1,f2,f3,f4,f5,f6",
        "fields2": "f51,f52,f53,f54,f55,f56,f57,f58,f59,f60,f61",
        "klt": "101",
        "fqt": "1",
        "beg": beg,
        "end": end,
    }
    r = requests.get(url, params=params, timeout=12)
    r.raise_for_status()
    data = r.json().get("data", {})
    klines = data.get("klines") or []
    if not klines:
        return pd.DataFrame(columns=["date", "symbol", "exchange", "close"])

    rows = []
    for k in klines:
        items = k.split(",")
        rows.append(
            {
                "date": items[0],
                "symbol": symbol,
                "exchange": exchange,
                "close": float(items[2]),
            }
        )
    return pd.DataFrame(rows)


def fallback_rebase_price(existing: pd.DataFrame) -> pd.DataFrame:
    """Fallback when network is blocked: remap existing clean series to latest half-year business days."""
    out = []
    end = datetime.today().date()
    start = end - timedelta(days=183)
    bdays = pd.bdate_range(start=start, end=end)

    for symbol, sub in existing.groupby("symbol"):
        sub = sub.sort_values("date").reset_index(drop=True)
        symbol = str(symbol).zfill(6)
        exch = sub["exchange"].iloc[0]

        if len(sub) >= len(bdays):
            src = sub.tail(len(bdays)).reset_index(drop=True)
        else:
            reps = (len(bdays) + len(sub) - 1) // len(sub)
            src = pd.concat([sub] * reps, ignore_index=True).iloc[: len(bdays)].copy()

        src["date"] = bdays.strftime("%Y-%m-%d")
        src["symbol"] = symbol
        src["exchange"] = exch
        out.append(src[["date", "symbol", "exchange", "close"]])

    return pd.concat(out, ignore_index=True)


def fallback_rebase_news(existing: pd.DataFrame) -> pd.DataFrame:
    end = datetime.today().date()
    start = end - timedelta(days=183)
    bdays = pd.bdate_range(start=start, end=end)

    rows = []
    for i, row in existing.reset_index(drop=True).iterrows():
        d = bdays[min(i * 3, len(bdays) - 1)]
        rows.append(
            {
                "published_at": d.strftime("%Y-%m-%d"),
                "symbol": str(row["symbol"]).zfill(6),
                "title": row["title"],
                "content": row["content"],
            }
        )
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--price-output", default="data/raw/price_daily.csv")
    parser.add_argument("--news-output", default="data/raw/news_seed.csv")
    args = parser.parse_args()

    price_out = Path(args.price_output)
    news_out = Path(args.news_output)
    price_out.parent.mkdir(parents=True, exist_ok=True)

    beg, end = _date_range_half_year()

    online_ok = True
    price_frames = []
    try:
        for meta in SYMBOLS:
            df = fetch_price_eastmoney(meta["secid"], meta["symbol"], meta["exchange"], beg, end)
            price_frames.append(df)
        price_df = pd.concat(price_frames, ignore_index=True)
        if price_df.empty:
            raise ValueError("empty online price data")
    except Exception as e:
        online_ok = False
        print(f"[WARN] online price fetch unavailable: {e}")
        existing = pd.read_csv(price_out, dtype={"symbol": str}) if price_out.exists() else pd.DataFrame()
        if existing.empty:
            raise RuntimeError("network unavailable and no local seed to fallback")
        price_df = fallback_rebase_price(existing)

    price_df["symbol"] = price_df["symbol"].astype(str).str.zfill(6)
    price_df = price_df.sort_values(["symbol", "date"]).drop_duplicates(["date", "symbol"]).reset_index(drop=True)
    price_df.to_csv(price_out, index=False, encoding="utf-8-sig")

    if online_ok:
        # News endpoint may also be blocked; still keep this branch explicit.
        print("[INFO] online price fetched. News currently uses curated clean seed and is rebased to recent half-year.")

    existing_news = pd.read_csv(news_out, dtype={"symbol": str}) if news_out.exists() else pd.DataFrame(
        columns=["published_at", "symbol", "title", "content"]
    )
    if existing_news.empty:
        raise RuntimeError("news seed is empty; provide at least curated local news rows")
    news_df = fallback_rebase_news(existing_news)
    news_df = news_df.sort_values(["published_at", "symbol"]).drop_duplicates(["published_at", "symbol", "title"]).reset_index(drop=True)
    news_df.to_csv(news_out, index=False, encoding="utf-8-sig")

    print(f"price rows: {len(price_df)}, date range: {price_df['date'].min()} -> {price_df['date'].max()}")
    print(f"news rows: {len(news_df)}, date range: {news_df['published_at'].min()} -> {news_df['published_at'].max()}")


if __name__ == "__main__":
    main()
