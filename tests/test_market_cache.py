import pandas as pd

from src.market_cache import load_candles, save_candles, cache_is_fresh


def test_sqlite_cache_round_trip(tmp_path, monkeypatch):
    db_path = tmp_path / "prices.sqlite3"
    monkeypatch.setenv("MSL_CACHE_DB", str(db_path))
    index = pd.date_range("2026-01-01", periods=3, freq="D")
    frame = pd.DataFrame({
        "Open": [1, 2, 3], "High": [2, 3, 4], "Low": [.5, 1.5, 2.5],
        "Close": [1.5, 2.5, 3.5], "Volume": [10, 20, 30]
    }, index=index)
    assert save_candles("TEST-USD", frame) == 3
    loaded = load_candles("TEST-USD", "max")
    assert len(loaded) == 3
    assert loaded["Close"].tolist() == [1.5, 2.5, 3.5]


def test_missing_cache_is_not_fresh(tmp_path, monkeypatch):
    monkeypatch.setenv("MSL_CACHE_DB", str(tmp_path / "empty.sqlite3"))
    assert cache_is_fresh("MISSING-USD") is False
