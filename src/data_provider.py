"""Fast market-data adapters: Binance public candles for crypto, Yahoo fallback."""
from __future__ import annotations
from collections.abc import Iterable
from datetime import datetime, timedelta, timezone
from urllib.parse import urlencode
from urllib.request import Request, urlopen
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import pandas as pd

OHLC = ["Open", "High", "Low", "Close"]
PERIOD_DAYS = {"1y": 365, "2y": 730, "5y": 1825, "10y": 3650, "max": 3650}
BINANCE_BASE = "https://data-api.binance.vision/api/v3/klines"


def _binance_symbol(symbol: str) -> str | None:
    """Map the app's common Yahoo-style crypto tickers to Binance USDT spot pairs."""
    if not symbol.endswith("-USD"):
        return None
    base = symbol[:-4]
    aliases = {"BTC": "BTC", "ETH": "ETH", "SOL": "SOL", "BNB": "BNB", "XRP": "XRP"}
    return aliases.get(base, base) + "USDT"


def download_binance_daily(symbol: str, period: str = "5y") -> pd.DataFrame:
    """Fetch daily candles directly from Binance; paginate in 1000-candle chunks."""
    pair = _binance_symbol(symbol)
    if not pair:
        raise ValueError("Not a supported Binance USD crypto ticker.")
    days = PERIOD_DAYS.get(period, 1825)
    start_ms = int((datetime.now(timezone.utc) - timedelta(days=days)).timestamp() * 1000)
    rows = []
    while True:
        query = urlencode({"symbol": pair, "interval": "1d", "startTime": start_ms, "limit": 1000})
        request = Request(f"{BINANCE_BASE}?{query}", headers={"User-Agent": "MultiMarketSignalLab/1.0"})
        with urlopen(request, timeout=12) as response:
            chunk = json.loads(response.read().decode("utf-8"))
        if not chunk:
            break
        rows.extend(chunk)
        next_start = int(chunk[-1][0]) + 86400000
        if len(chunk) < 1000 or next_start <= start_ms:
            break
        start_ms = next_start
    if not rows:
        raise ValueError(f"Binance returned no daily candles for {pair}.")
    frame = pd.DataFrame(rows, columns=[
        "OpenTime", "Open", "High", "Low", "Close", "Volume", "CloseTime",
        "QuoteVolume", "Trades", "TakerBuyBase", "TakerBuyQuote", "Ignore"
    ])
    frame.index = pd.to_datetime(frame.pop("OpenTime"), unit="ms", utc=True).tz_convert(None)
    for column in ["Open", "High", "Low", "Close", "Volume"]:
        frame[column] = pd.to_numeric(frame[column], errors="coerce")
    return frame[["Open", "High", "Low", "Close", "Volume"]].dropna(subset=OHLC).sort_index()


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


def download_market_data(symbols: Iterable[str], period: str = "10y", batch_size: int = 20):
    """Fetch crypto histories concurrently from Binance; use Yahoo for other symbols."""
    symbols = list(dict.fromkeys(s.strip().upper() for s in symbols if s.strip()))
    if not symbols:
        return {}, {}
    frames, errors = {}, {}
    crypto_symbols = [s for s in symbols if _binance_symbol(s)]
    yahoo_symbols = [s for s in symbols if not _binance_symbol(s)]

    # Independent Binance symbols can be fetched concurrently; each history is paged.
    if crypto_symbols:
        with ThreadPoolExecutor(max_workers=min(6, len(crypto_symbols))) as pool:
            futures = {pool.submit(download_binance_daily, symbol, period): symbol for symbol in crypto_symbols}
            for future in as_completed(futures):
                symbol = futures[future]
                try:
                    frames[symbol] = future.result()
                except Exception as exc:
                    errors[symbol] = f"Binance public data failed: {exc}"

    if yahoo_symbols:
        import yfinance as yf
        for offset in range(0, len(yahoo_symbols), max(1, batch_size)):
            batch = yahoo_symbols[offset:offset + max(1, batch_size)]
            try:
                raw = yf.download(tickers=batch, period=period, interval="1d", auto_adjust=True,
                    group_by="ticker", threads=True, progress=False, timeout=20, multi_level_index=True)
                batch_frames, batch_errors = split_batch_download(raw, batch)
                frames.update(batch_frames)
                errors.update(batch_errors)
            except Exception as exc:
                for symbol in batch:
                    errors[symbol] = f"Yahoo batch failed: {exc}"
    return frames, errors
