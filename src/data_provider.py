"""Batched Yahoo Finance daily OHLC downloader with defensive parsing."""
from __future__ import annotations
from collections.abc import Iterable
import pandas as pd

OHLC = ["Open", "High", "Low", "Close"]

def split_batch_download(data: pd.DataFrame, symbols: Iterable[str]) -> tuple[dict[str, pd.DataFrame], dict[str, str]]:
    """Split yfinance's flat or either-order MultiIndex result into per-symbol frames."""
    symbols = list(dict.fromkeys(symbols))
    found, errors = {}, {}
    if data is None or data.empty:
        return {}, {s: "No rows returned by Yahoo Finance (possibly rate-limited)." for s in symbols}
    for symbol in symbols:
        try:
            if not isinstance(data.columns, pd.MultiIndex):
                if len(symbols) != 1:
                    raise ValueError("Provider returned flat columns for a multi-symbol request.")
                frame = data.copy()
            else:
                levels = [list(map(str, data.columns.get_level_values(i).unique())) for i in range(data.columns.nlevels)]
                ticker_level = next((i for i, values in enumerate(levels) if symbol in values), None)
                if ticker_level is None:
                    raise ValueError("Ticker missing from batch response.")
                frame = data.xs(symbol, axis=1, level=ticker_level, drop_level=True)
                if isinstance(frame.columns, pd.MultiIndex):
                    frame.columns = frame.columns.get_level_values(-1)
            frame.columns = [str(c).title() for c in frame.columns]
            if not set(OHLC).issubset(frame.columns):
                raise ValueError("Response is missing required OHLC columns.")
            keep = OHLC + (["Volume"] if "Volume" in frame.columns else [])
            frame = frame[keep].copy()
            for col in keep:
                frame[col] = pd.to_numeric(frame[col], errors="coerce")
            frame = frame.dropna(subset=OHLC).sort_index()
            frame = frame[~frame.index.duplicated(keep="last")]
            if frame.empty:
                raise ValueError("No valid OHLC rows in response.")
            found[symbol] = frame
        except Exception as exc:
            errors[symbol] = str(exc)
    return found, errors

def download_market_data(symbols: Iterable[str], period: str = "10y", batch_size: int = 7):
    """Download symbols in small multi-ticker batches, not one request per instrument."""
    symbols = list(dict.fromkeys(s.strip().upper() for s in symbols if s.strip()))
    if not symbols:
        return {}, {}
    if batch_size < 1:
        raise ValueError("batch_size must be positive")
    import yfinance as yf
    frames, errors = {}, {}
    for start in range(0, len(symbols), batch_size):
        batch = symbols[start:start + batch_size]
        try:
            raw = yf.download(tickers=batch, period=period, interval="1d", auto_adjust=True,
                group_by="ticker", threads=False, progress=False, timeout=45, multi_level_index=True)
            batch_frames, batch_errors = split_batch_download(raw, batch)
            frames.update(batch_frames)
            errors.update(batch_errors)
        except Exception as exc:
            for symbol in batch:
                errors[symbol] = f"Batch download failed: {exc}"
    return frames, errors
