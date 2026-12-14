from __future__ import annotations
import sys
import time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent / "src"))

import pandas as pd
import streamlit as st
import yfinance as yf
from strategy import FEATURES, fit_and_evaluate, create_signal, simple_holdout_backtest

st.set_page_config(page_title="Multi-Market Signal Lab", page_icon="📈", layout="wide")
st.title("📈 Multi-Market Signal Lab")
st.caption("Machine-learning research • Long & short candidates • Real market data • Manual decisions only")
st.warning(
    "Research only — not financial advice. No strategy guarantees profits. Short selling can create "
    "losses beyond the initial margin. This app does not place orders. Paper-test before considering capital."
)

WATCHLISTS = {
    "Crypto": ["BTC-USD", "ETH-USD", "SOL-USD", "BNB-USD", "XRP-USD"],
    "Forex": ["EURUSD=X", "GBPUSD=X", "USDJPY=X", "AUDUSD=X", "EURGBP=X"],
    "Stocks / ETFs": ["SPY", "QQQ", "IWM", "GLD", "AAPL", "MSFT", "NVDA"],
}

@st.cache_data(ttl=900, show_spinner=False)
def download_prices(symbol: str, period: str) -> pd.DataFrame:
    last_error = None
    for attempt in range(3):
        try:
            data = yf.download(
                symbol, period=period, interval="1d", auto_adjust=True,
                progress=False, threads=False, timeout=35,
            )
            if data is None or data.empty:
                raise ValueError("Yahoo Finance returned no rows (possibly rate-limited).")
            if isinstance(data.columns, pd.MultiIndex):
                data.columns = data.columns.get_level_values(0)
            required = ["Open", "High", "Low", "Close"]
            if not set(required).issubset(data.columns):
                raise ValueError("Downloaded data is missing OHLC fields.")
            keep = required + (["Volume"] if "Volume" in data.columns else [])
            result = data[keep].dropna(subset=required)
            if result.empty:
                raise ValueError("Yahoo Finance returned no usable OHLC rows.")
            return result
        except Exception as exc:
            last_error = exc
            if attempt < 2:
                time.sleep(8 * (attempt + 1))
    raise RuntimeError(f"{symbol}: download failed after 3 attempts: {last_error}")

with st.sidebar:
    st.header("Research settings")
    capital = st.number_input("Starting capital (£ equivalent)", 50.0, 100000.0, 500.0, 50.0)
    risk = st.select_slider(
        "Risk budget per trade", options=[0.0025, 0.005, 0.0075, 0.01], value=0.005,
        format_func=lambda v: f"{v*100:.2f}% (about £{capital*v:.2f})",
    )
    period = st.selectbox("Historical data", ["5y", "10y", "max"], index=1)
    horizon = st.selectbox("Holding horizon", [3, 5, 10], index=1, format_func=lambda v: f"{v} trading days")
    cost_bps = st.slider("Estimated cost per side (basis points)", 0, 50, 10,
                         help="Include spread, commission and slippage. 10 bps = 0.10% per side.")
    threshold = st.slider("Minimum model score", 0.40, 0.80, 0.55, 0.01)
    st.caption("A 70/30 chronological split keeps later data out of model fitting during evaluation.")

st.subheader("Choose markets")
groups = st.multiselect("Market groups", list(WATCHLISTS), default=list(WATCHLISTS))
symbols = []
for group in groups:
    symbols.extend(WATCHLISTS[group])
custom = st.text_input("Additional Yahoo Finance symbols", placeholder="e.g. LTC-USD, EURJPY=X, TSLA")
if custom.strip():
    symbols.extend(s.strip().upper() for s in custom.split(",") if s.strip())
symbols = list(dict.fromkeys(symbols))
st.caption(f"{len(symbols)} instruments selected. Data is daily and fetched from Yahoo Finance when you run the analysis.")

if st.button("Download real data, backtest & generate signals", type="primary", use_container_width=True):
    if not symbols:
        st.error("Choose at least one market group or enter a ticker.")
    else:
        signal_rows, metric_rows, trade_frames, errors = [], [], [], []
        progress = st.progress(0.0)
        status = st.empty()
        for idx, symbol in enumerate(symbols):
            status.write(f"Downloading and analysing {symbol} ({idx + 1}/{len(symbols)})…")
            try:
                # Space requests out to reduce Yahoo Finance rate limiting.
                if idx > 0:
                    time.sleep(3)
                raw = download_prices(symbol, period)
                features, model, holdout, ml = fit_and_evaluate(
                    raw, horizon=horizon, cost_bps=2 * cost_bps
                )
                trades, backtest = simple_holdout_backtest(
                    holdout, initial_capital=capital, risk_fraction=risk,
                    min_probability=threshold, cost_bps=cost_bps, horizon=horizon,
                )
                latest = features.loc[features.FeaturesReady].iloc[-1]
                signal = create_signal(latest, model, threshold)
                signal.update({
                    "Symbol": symbol, "AsOf": str(features.index[-1].date()),
                    "LatestClose": float(latest.Close), "DataBars": int(len(raw)),
                    "DataStart": str(raw.index.min().date()),
                    "DataEnd": str(raw.index.max().date()),
                })
                signal_rows.append(signal)
                metric_rows.append({"Symbol": symbol, **ml, **backtest})
                if not trades.empty:
                    trades.insert(0, "Symbol", symbol)
                    trade_frames.append(trades)
            except Exception as exc:
                errors.append({"Symbol": symbol, "Error": str(exc)[:300]})
            progress.progress((idx + 1) / len(symbols))
        st.session_state["signals"] = pd.DataFrame(signal_rows)
        st.session_state["metrics"] = pd.DataFrame(metric_rows)
        st.session_state["trades"] = pd.concat(trade_frames, ignore_index=True) if trade_frames else pd.DataFrame()
        st.session_state["errors"] = pd.DataFrame(errors)
        st.session_state["data_run_at"] = pd.Timestamp.now(tz="UTC").strftime("%Y-%m-%d %H:%M UTC")
        st.session_state["config"] = {
            "capital": capital, "risk": risk, "horizon": horizon,
            "cost_bps": cost_bps, "threshold": threshold,
        }
        status.success("Research run complete. Review the holdout results and skipped symbols below.")

if "signals" in st.session_state:
    st.caption(f"Last run: {st.session_state['data_run_at']} • Prices may be delayed; verify with your broker.")
    signals = st.session_state["signals"]
    st.subheader("Latest candidate signals")
    if not signals.empty:
        columns = [c for c in ["Symbol", "AsOf", "Signal", "LatestClose", "P_long", "P_short", "P_neutral", "Stop", "Target_2R", "RSI14"] if c in signals]
        st.dataframe(signals[columns], use_container_width=True, hide_index=True)
        st.download_button("Download signals CSV", signals.to_csv(index=False), "latest_signals.csv", "text/csv", use_container_width=True)
    metrics = st.session_state["metrics"]
    st.subheader("Out-of-sample performance")
    if not metrics.empty:
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Symbols evaluated", len(metrics))
        c2.metric("Holdout trades", int(metrics.Trades.sum()))
        c3.metric("Mean per-symbol return", f"{metrics.TotalReturnPct.mean():.2f}%")
        c4.metric("Mean balanced accuracy", f"{metrics.balanced_accuracy.mean()*100:.1f}%")
        view = ["Symbol", "train_start", "train_end", "test_start", "test_end", "Trades", "WinRatePct", "ProfitFactor", "TotalReturnPct", "MaxDrawdownPct", "balanced_accuracy"]
        st.dataframe(metrics[view], use_container_width=True, hide_index=True)
        st.download_button("Download holdout metrics CSV", metrics.to_csv(index=False), "holdout_metrics.csv", "text/csv", use_container_width=True)
        st.info("Each ticker is simulated as a separate account using the same starting capital. These returns are not a combined £500 multi-asset portfolio.")
    trades = st.session_state["trades"]
    if not trades.empty:
        st.subheader("Historical holdout trade log")
        st.dataframe(trades, use_container_width=True, hide_index=True)
        st.download_button("Download trade log CSV", trades.to_csv(index=False), "holdout_trades.csv", "text/csv", use_container_width=True)
    errors = st.session_state["errors"]
    if not errors.empty:
        st.subheader("Symbols not evaluated")
        st.warning(f"{len(errors)} of {len(signals) + len(errors)} symbols could not be analysed. The data provider may be rate-limiting requests; wait and retry a smaller selection.")
        st.dataframe(errors, use_container_width=True, hide_index=True)
    if signals.empty and not errors.empty:
        st.error("No signals were generated. This run did not complete successfully; check the errors above and try one market group first.")
    elif signals.empty and metrics.empty:
        st.info("No completed analysis is stored in this browser session yet. Select one market group and run the analysis.")

with st.expander("Model, backtest and limitations"):
    st.markdown("""
    **Model:** Random Forest classifier with lagged returns, EMA gaps, RSI, ATR, candle range, volume z-score and prior breakout/breakdown features. It scores LONG, SHORT and NEUTRAL outcomes. Scores are not calibrated probabilities.

    **Labels and timing:** The target is the return from the next session's open to the open after the selected holding horizon. This avoids assuming a fill at the same close used to calculate the signal. The model is fitted on the first 70% of labelled history and evaluated on the later 30%, in chronological order.

    **Backtest:** Non-overlapping positions, next-open entry, horizon-open exit, estimated round-trip transaction costs, 2-ATR risk sizing and a 95% notional cap. It is still a simplified simulation: no intraday stop/target execution, variable spread, market impact, short borrow fees/availability, funding, taxes, dividends, currency conversion, portfolio correlations or broker minimums.

    **Real data:** Yahoo Finance daily OHLC data is downloaded at runtime and cached for 15 minutes. It can be delayed, adjusted, incomplete or unavailable. Confirm every instrument and quote with the intended broker. Forex/crypto/stock trading hours and costs differ materially.

    **Capital:** £500 is a research assumption. A 0.5% risk budget is £2.50 before slippage/gaps. The per-symbol tests each start with £500 independently; do not add their returns together. Short positions can lose more than the initial margin. No daily return target is promised.

    **Validation:** A single holdout split can still be noisy and is not proof of a durable edge. Run paper trading prospectively, include realistic broker-specific costs, and avoid tuning settings against the holdout results.
    """)

st.caption("No broker connection, account credentials, private keys or automatic order execution. Research and signal generation only.")
