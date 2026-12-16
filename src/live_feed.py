"""Background Binance public WebSocket ticker feed for the Streamlit dashboard."""
from __future__ import annotations
import json
import threading
import time
from typing import Any

import websocket


class BinanceTickerFeed:
    """One reconnecting combined-stream connection shared by Streamlit sessions."""

    def __init__(self, symbols: tuple[str, ...]):
        self.symbols = tuple(dict.fromkeys(s.upper() for s in symbols))
        self._lock = threading.Lock()
        self._prices: dict[str, dict[str, Any]] = {}
        self._candles: dict[str, dict[str, Any]] = {}
        self._thread: threading.Thread | None = None
        self._connected = False
        self._last_message = 0.0

    def start(self) -> None:
        if self._thread and self._thread.is_alive():
            return
        self._thread = threading.Thread(target=self._run, daemon=True, name="binance-ticker-feed")
        self._thread.start()

    def _run(self) -> None:
        streams = "/".join(stream for s in self.symbols for stream in (f"{s.lower()}usdt@ticker", f"{s.lower()}usdt@kline_1m"))
        url = f"wss://data-stream.binance.vision/stream?streams={streams}"
        while True:
            try:
                app = websocket.WebSocketApp(
                    url,
                    on_open=self._on_open,
                    on_message=self._on_message,
                    on_error=self._on_error,
                    on_close=self._on_close,
                )
                app.run_forever(ping_interval=20, ping_timeout=10, reconnect=0)
            except Exception:
                with self._lock:
                    self._connected = False
            time.sleep(3)

    def _on_open(self, _ws) -> None:
        with self._lock:
            self._connected = True

    def _on_message(self, _ws, message: str) -> None:
        try:
            payload = json.loads(message).get("data", {})
            symbol = payload.get("s", "")
            if not symbol.endswith("USDT"):
                return
            key = symbol[:-4] + "-USD"
            now = time.time()
            if "P" in payload:
                item = {
                    "Symbol": key, "Price": float(payload["c"]),
                    "24h Change %": float(payload["P"]),
                    "24h High": float(payload["h"]), "24h Low": float(payload["l"]),
                    "24h Quote Volume": float(payload["q"]), "Updated": now,
                }
                with self._lock:
                    self._prices[key] = item
                    self._last_message = now
            elif "k" in payload:
                k = payload["k"]
                candle = {
                    "Symbol": key,
                    "Open time": time.strftime("%H:%M:%S", time.gmtime(k["t"] / 1000)),
                    "Open": float(k["o"]), "High": float(k["h"]),
                    "Low": float(k["l"]), "Close": float(k["c"]),
                    "Volume": float(k["v"]), "Closed": bool(k["x"]), "Updated": now,
                }
                with self._lock:
                    self._candles[key] = candle
                    self._last_message = now
        except (ValueError, KeyError, TypeError, json.JSONDecodeError):
            return

    def _on_error(self, _ws, _error) -> None:
        with self._lock:
            self._connected = False

    def _on_close(self, _ws, _code, _message) -> None:
        with self._lock:
            self._connected = False

    def snapshot(self) -> tuple[list[dict[str, Any]], list[dict[str, Any]], bool, float]:
        with self._lock:
            rows = [dict(self._prices[s]) for s in self.symbols if s in self._prices]
            candles = [dict(self._candles[s]) for s in self.symbols if s in self._candles]
            connected = self._connected
            last_message = self._last_message
        return rows, candles, connected, last_message
