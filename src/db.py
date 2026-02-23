from __future__ import annotations

import sqlite3
from pathlib import Path

import pandas as pd


def init_db(db_path: str = "data/interim/mvp.sqlite") -> str:
    """Initialize SQLite database and required tables."""
    db_file = Path(db_path)
    db_file.parent.mkdir(parents=True, exist_ok=True)

    conn = sqlite3.connect(db_file)
    cur = conn.cursor()
    cur.execute(
        """
        CREATE TABLE IF NOT EXISTS prices (
            date TEXT NOT NULL,
            symbol TEXT NOT NULL,
            exchange TEXT,
            close REAL NOT NULL,
            PRIMARY KEY (date, symbol)
        )
        """
    )
    cur.execute(
        """
        CREATE TABLE IF NOT EXISTS news (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            published_at TEXT NOT NULL,
            symbol TEXT NOT NULL,
            title TEXT NOT NULL,
            content TEXT,
            UNIQUE (published_at, symbol, title)
        )
        """
    )
    conn.commit()
    conn.close()
    return str(db_file)


def upsert_prices(df: pd.DataFrame, db_path: str = "data/interim/mvp.sqlite") -> int:
    required = {"date", "symbol", "exchange", "close"}
    if not required.issubset(df.columns):
        missing = required.difference(df.columns)
        raise ValueError(f"prices missing columns: {missing}")

    conn = sqlite3.connect(db_path)
    cur = conn.cursor()
    rows = df[list(required)].copy()
    cur.executemany(
        """
        INSERT INTO prices (date, symbol, exchange, close)
        VALUES (?, ?, ?, ?)
        ON CONFLICT(date, symbol) DO UPDATE SET
          exchange = excluded.exchange,
          close = excluded.close
        """,
        rows[["date", "symbol", "exchange", "close"]].itertuples(index=False, name=None),
    )
    conn.commit()
    n = len(rows)
    conn.close()
    return n


def upsert_news(df: pd.DataFrame, db_path: str = "data/interim/mvp.sqlite") -> int:
    required = {"published_at", "symbol", "title", "content"}
    if not required.issubset(df.columns):
        missing = required.difference(df.columns)
        raise ValueError(f"news missing columns: {missing}")

    conn = sqlite3.connect(db_path)
    cur = conn.cursor()
    rows = df[["published_at", "symbol", "title", "content"]].copy()
    cur.executemany(
        """
        INSERT INTO news (published_at, symbol, title, content)
        VALUES (?, ?, ?, ?)
        ON CONFLICT(published_at, symbol, title) DO UPDATE SET
          content = excluded.content
        """,
        rows.itertuples(index=False, name=None),
    )
    conn.commit()
    n = len(rows)
    conn.close()
    return n


def read_prices(db_path: str = "data/interim/mvp.sqlite") -> pd.DataFrame:
    conn = sqlite3.connect(db_path)
    df = pd.read_sql_query("SELECT date, symbol, exchange, close FROM prices ORDER BY date, symbol", conn)
    conn.close()
    return df


def read_news(db_path: str = "data/interim/mvp.sqlite") -> pd.DataFrame:
    conn = sqlite3.connect(db_path)
    df = pd.read_sql_query(
        "SELECT published_at, symbol, title, content FROM news ORDER BY published_at, symbol", conn
    )
    conn.close()
    return df
