from __future__ import annotations

import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data import build_inference_features, build_samples
from src.db import init_db, read_news, read_prices


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--db-path", default="data/interim/mvp.sqlite")
    parser.add_argument("--k", type=int, default=3, help="quant lookback for return/news/vol")
    parser.add_argument("--h", type=int, default=1, help="prediction horizon, T+h")
    parser.add_argument("--news-lookback-days", type=int, default=3, help="text window for past N days")
    parser.add_argument("--output", default="data/processed/samples.csv")
    parser.add_argument("--inference-output", default="data/processed/inference_features.csv")
    args = parser.parse_args()

    init_db(args.db_path)
    prices = read_prices(args.db_path)
    news = read_news(args.db_path)
    samples = build_samples(prices, news, k=args.k, h=args.h, news_lookback_days=args.news_lookback_days)
    inference = build_inference_features(prices, news, k=args.k, news_lookback_days=args.news_lookback_days)

    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    samples.to_csv(out, index=False)

    inf_out = Path(args.inference_output)
    inf_out.parent.mkdir(parents=True, exist_ok=True)
    inference.to_csv(inf_out, index=False)

    print(f"pipeline done: {len(samples)} samples -> {out}")
    print(f"inference features: {len(inference)} rows -> {inf_out}")


if __name__ == "__main__":
    main()
