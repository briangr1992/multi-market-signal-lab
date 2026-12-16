# Multi-Market Signal Lab — Final Research Build

A mobile-friendly Streamlit dashboard for researching long/short candidate signals across crypto, FX and stocks/ETFs. It downloads **real daily historical OHLC prices** from Binance for supported crypto pairs and Yahoo Finance for other instruments, shows a live Binance crypto ticker stream, trains a Random Forest classifier, evaluates it chronologically and exports CSV results. It does not connect to a broker or place orders.

> Research software, not financial advice. No return is guaranteed. Model scores are not calibrated probabilities. Short selling can create losses beyond the initial margin. Use paper trading first.

## 1. Run on Windows

```powershell
cd multi_market_signal_lab
py -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
streamlit run app.py
```

Open `http://localhost:8501` on the computer.

## 2. Test on iPhone

### Same Wi-Fi as your Windows PC

1. On Windows run `ipconfig` and note the PC's IPv4 address.
2. Start Streamlit with:

   ```powershell
   streamlit run app.py --server.address 0.0.0.0
   ```
3. Allow Python through Windows Firewall on a **private** network if asked.
4. On the iPhone, connected to the same Wi-Fi, open Safari and visit `http://PC-IP-ADDRESS:8501`.

The PC must remain on. Do not expose the development server directly to the public internet.

### Access from anywhere

1. Push the project folder contents to a GitHub repository (do not upload `.venv`, cache folders or `__pycache__`).
2. Sign in to Streamlit Community Cloud and create an app from that repository, with `app.py` as the main file.
3. Wait for dependency installation and app deployment; open the generated HTTPS app URL in iPhone Safari.

The crypto market-data feed needs no API key or broker login. A public deployment is accessible to anyone with its URL unless you add hosting-level access controls. The interface uses a responsive dark research-workspace layout with separate Signals, Backtest, Trade log and Downloads tabs.

## 3. Real market data

Crypto history for USD-quoted pairs (for example BTC-USD and ETH-USD) is fetched directly from Binance public market-data REST endpoints, with up to 1,000 candles per request and independent symbols fetched concurrently. A shared Binance public WebSocket connection streams live ticker updates and forming one-minute OHLC candles for BTC, ETH, SOL, BNB and XRP; the dashboard redraws the live tables every three seconds without rerunning the research model. These public endpoints do not require an API key. The WebSocket reconnects after interruptions. Other instruments continue to use Yahoo Finance batched daily data. Historical candles are also stored in a local SQLite database (`data/market_cache.sqlite3`) and reused when the latest data is sufficiently recent. Set `MSL_CACHE_DB` to a file path on a persistent mounted volume (for example `/var/data/market_cache.sqlite3`) to preserve the database across Render restarts and deploys. Without a persistent disk, the database is still a disk cache but may be erased when the host replaces the service instance. Crypto prices are Binance spot USDT quotes displayed as USD-reference prices, not a promise of exact USD conversion. Data availability and regional access can vary. Starter symbols:

- Crypto: `BTC-USD`, `ETH-USD`, `SOL-USD`, `BNB-USD`, `XRP-USD`
- Forex: `EURUSD=X`, `GBPUSD=X`, `USDJPY=X`, `AUDUSD=X`, `EURGBP=X`
- Stocks/ETFs: `SPY`, `QQQ`, `IWM`, `GLD`, `AAPL`, `MSFT`, `NVDA`

You can add other Yahoo Finance tickers in the app. Provider coverage, symbol syntax, delays and data availability can change. The ZIP does not bundle fabricated or stale price data; it fetches data when run and shows the actual date range received.

## 4. Model and backtest

- Features: lagged returns, EMA 20/50/200 gaps, RSI(14), ATR(14), candle range, volume z-score and prior 20-bar breakout/breakdown distances.
- Labels: forward return from the **next session open** to the open after the selected holding horizon; neutral labels include the configured round-trip cost threshold.
- Model: Random Forest classifier with fixed parameters and class balancing.
- Evaluation: chronological first 70% training / later 30% holdout; no random shuffle. The final model is refit on all labelled history only after the holdout score is measured.
- Simulation: non-overlapping positions, next-open entry, horizon-open exit, estimated costs, 2-ATR risk sizing and a 95% notional cap.
- Signals: LONG_CANDIDATE, SHORT_CANDIDATE or NO_TRADE with class scores, ATR-based stop reference and 2R target reference.

## 5. Risk assumptions and known limitations

Default capital is £500 and default risk budget is 0.5% (£2.50) per simulated trade. Each symbol's holdout is simulated as a separate £500 account; the dashboard's per-symbol returns are **not** a combined portfolio return. Do not add them together.

This is not execution-grade. It does not model intraday stop/target fills, variable bid/ask spreads, market impact, short borrow availability/fees, perpetual funding, FX conversion, taxes, dividends, portfolio correlations, concurrent positions, broker minimums or actual order fills. A gap or slippage can exceed the planned risk amount. Forex, crypto and equities have different sessions, liquidity and cost structures. A 70/30 split can still produce noisy results; a positive backtest is not proof of a future edge.

Do not tune parameters against the holdout period. Paper-trade prospective signals for several months and compare against a passive benchmark with realistic broker-specific costs before considering real capital. There is no daily profit target or guarantee.

## 6. Command-line research

```powershell
python src/run_research.py --period 10y --capital 500 --risk 0.005 --horizon 5
```

Optional custom symbols:

```powershell
python src/run_research.py --symbols BTC-USD EURUSD=X SPY
```

CSV outputs are written to `outputs/`.

## 7. Software tests

```powershell
pytest -q
```

Tests use synthetic data only to check software behaviour and timing logic. They are **not** trading-performance evidence.

## 8. Add it to the iPhone Home Screen

Once the hosted HTTPS app is open in Safari, tap **Share** → **Add to Home Screen**. This creates a convenient launcher for the web app; it is not a native iOS trading app and still requires an internet connection.
