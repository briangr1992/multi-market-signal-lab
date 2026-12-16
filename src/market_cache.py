"""SQLite OHLC cache so successful history downloads survive app reruns/restarts.

Set MSL_CACHE_DB to a path on a persistent mounted volume (for example /var/data/
on a Render disk) to retain data across service deployments. Without a persistent
volume the database remains a useful process-local disk cache but may be ephemeral.
"""
from __future__ import annotations
import os
import sqlite3
from pathlib import Path
import pandas as pd

OHLCV = ["Open", "High", "Low", "Close", "Volume"]


def _db_path() -> Path:
    path = Path(os.getenv("MSL_CACHE_DB", "data/market_cache.sqlite3"))
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def _connect():
    connection = sqlite3.connect(_db_path(), timeout=20)
    connection.execute("PRAGMA journal_mode=WAL")
    connection.execute("""
        CREATE TABLE IF NOT EXISTS daily_candles (
            symbol TEXT NOT NULL,
            candle_time TEXT NOT NULL,
            open REAL, high REAL, low REAL, close REAL, volume REAL,
            PRIMARY KEY(symbol, candle_time)
        )
    """)
    return connection


def save_candles(symbol: str, frame: pd.DataFrame) -> int:
    if frame is None or frame.empty:
        return 0
    rows = []
    for timestamp, row in frame.iterrows():
        values = [row.get(col, None) for col in OHLCV]
        values = [None if pd.isna(v) else float(v) for v in values]
        rows.append((symbol, pd.Timestamp(timestamp).isoformat(), *values))
    with _connect() as db:
        db.executemany("""
            INSERT INTO daily_candles(symbol,candle_time,open,high,low,close,volume)
            VALUES(?,?,?,?,?,?,?)
            ON CONFLICT(symbol,candle_time) DO UPDATE SET
              open=excluded.open, high=excluded.high, low=excluded.low,
              close=excluded.close, volume=excluded.volume
        """, rows)
    return len(rows)


def load_candles(symbol: str, period: str = "5y") -> pd.DataFrame:
    days = {"1y":365, "2y":730, "5y":1825, "10y":3650, "max":3650}.get(period,1825)
    with _connect() as db:
        rows = db.execute("""
            SELECT candle_time,open,high,low,close,volume
            FROM daily_candles WHERE symbol=? ORDER BY candle_time
        """, (symbol,)).fetchall()
    if not rows:
        return pd.DataFrame(columns=OHLCV, index=pd.DatetimeIndex([], name="Date"))
    frame = pd.DataFrame(rows, columns=["Date", *OHLCV])
    frame["Date"] = pd.to_datetime(frame["Date"])
    frame = frame.set_index("Date").sort_index()
    cutoff = pd.Timestamp.now(tz="UTC").tz_localize(None) - pd.Timedelta(days=days)
    return frame.loc[frame.index >= cutoff]


def cache_is_fresh(symbol: str, max_age_hours: int = 18) -> bool:
    with _connect() as db:
        row = db.execute("SELECT MAX(candle_time) FROM daily_candles WHERE symbol=?", (symbol,)).fetchone()
    if not row or not row[0]:
        return False
    last = pd.Timestamp(row[0])
    if last.tzinfo is not None:
        last = last.tz_convert(None)
    # A daily candle can legitimately be dated today while still being in progress.
    age = pd.Timestamp.now() - last
    return age <= pd.Timedelta(days=1) + pd.Timedelta(hours=max_age_hours)
