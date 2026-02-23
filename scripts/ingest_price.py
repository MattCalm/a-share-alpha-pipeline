from __future__ import annotations

import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pandas as pd

from src.db import init_db, upsert_prices


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default="data/raw/price_daily.csv")
    parser.add_argument("--db-path", default="data/interim/mvp.sqlite")
    args = parser.parse_args()

    init_db(args.db_path)
    df = pd.read_csv(args.input)
    n = upsert_prices(df, db_path=args.db_path)
    print(f"ingested prices: {n}")


if __name__ == "__main__":
    main()
