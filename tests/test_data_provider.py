import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import pandas as pd
from data_provider import split_batch_download, download_market_data

def make_multi(symbols, ticker_first=True):
    dates = pd.date_range("2024-01-01", periods=3)
    frames = {}
    for i, symbol in enumerate(symbols):
        base = 100 + i
        frames[symbol] = pd.DataFrame({
            "Open": [base, base + 1, base + 2], "High": [base + 2, base + 3, base + 4],
            "Low": [base - 1, base, base + 1], "Close": [base + 1, base + 2, base + 3],
            "Volume": [1000, 1100, 1200],
        }, index=dates)
    out = pd.concat(frames, axis=1)
    if not ticker_first:
        out = out.swaplevel(0, 1, axis=1).sort_index(axis=1)
    return out

def test_split_batch_ticker_first():
    frames, errors = split_batch_download(make_multi(["AAA", "BBB"]), ["AAA", "BBB"])
    assert not errors and set(frames) == {"AAA", "BBB"}
    assert list(frames["AAA"].columns) == ["Open", "High", "Low", "Close", "Volume"]
    assert frames["BBB"].Close.iloc[-1] == 104

def test_split_batch_ticker_second():
    frames, errors = split_batch_download(make_multi(["AAA", "BBB"], False), ["AAA", "BBB"])
    assert not errors and len(frames) == 2

def test_split_batch_reports_missing_ticker():
    frames, errors = split_batch_download(make_multi(["AAA"]), ["AAA", "MISSING"])
    assert "AAA" in frames and "MISSING" in errors

def test_download_uses_chunks_and_records_errors(monkeypatch):
    calls = []
    def fake_download(**kwargs):
        calls.append(kwargs["tickers"])
        return make_multi(kwargs["tickers"])
    import types, sys
    monkeypatch.setitem(sys.modules, "yfinance", types.SimpleNamespace(download=fake_download))
    frames, errors = download_market_data(["AAA", "BBB", "CCC", "DDD", "EEE"], batch_size=2)
    assert calls == [["AAA", "BBB"], ["CCC", "DDD"], ["EEE"]]
    assert len(frames) == 5 and not errors

def test_download_rejects_empty_symbols():
    frames, errors = download_market_data([])
    assert frames == {} and errors == {}
