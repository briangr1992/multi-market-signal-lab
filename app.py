from __future__ import annotations
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent / "src"))

import pandas as pd
import streamlit as st
from data_provider import download_market_data
from strategy import fit_and_evaluate, create_signal, simple_holdout_backtest
from market_strategy import backtest_market_aware
from live_feed import BinanceTickerFeed
from market_cache import load_candles, save_candles, cache_is_fresh


@st.cache_data(ttl=21600, show_spinner=False)
def cached_market_data(symbols: tuple[str, ...], period: str):
    """Load persistent SQLite candles first; download only symbols absent or stale."""
    frames, errors, missing = {}, {}, []
    for symbol in symbols:
        cached = load_candles(symbol, period)
        if not cached.empty and cache_is_fresh(symbol):
            frames[symbol] = cached
        else:
            missing.append(symbol)
    if missing:
        downloaded, download_errors = download_market_data(tuple(missing), period, batch_size=20)
        for symbol, frame in downloaded.items():
            save_candles(symbol, frame)
            frames[symbol] = frame
        errors.update(download_errors)
    return frames, errors

st.set_page_config(page_title="Signal Lab | Multi-Market Research", page_icon="📊", layout="wide")
st.markdown("""
<style>
.block-container{max-width:1440px;padding-top:1.4rem;padding-bottom:3rem}
[data-testid="stAppViewContainer"]{background:radial-gradient(ellipse at 12% 0%,#172b3b 0%,#0b1018 42%,#090d13 100%)}
[data-testid="stSidebar"]{background:#101722;border-right:1px solid #263545}
.hero{padding:1.4rem 1.6rem;border:1px solid #294456;border-radius:20px;background:linear-gradient(120deg,rgba(25,55,72,.96),rgba(17,28,42,.94));margin-bottom:1rem}
.eyebrow{color:#63e6be;font-size:.78rem;font-weight:800;letter-spacing:.16em;text-transform:uppercase}
.hero h1{font-size:2.15rem;margin:.25rem 0 .3rem;color:#f3f7fb}
.hero p{color:#b8c9d6;margin:0}
.pill{display:inline-block;padding:.25rem .65rem;border:1px solid #315365;border-radius:99px;color:#a9d9d1;font-size:.78rem;margin-right:.35rem}
.section-head{font-size:1.25rem;font-weight:750;color:#e9f1f7;margin:.4rem 0 .8rem}
div[data-testid="stMetric"]{background:#121d29;border:1px solid #263d4e;padding:1rem;border-radius:15px}
div[data-testid="stMetricLabel"]{color:#9db4c4}
.stButton>button[kind="primary"]{background:linear-gradient(90deg,#21b88a,#36d6aa);color:#061710;border:0;font-weight:800;min-height:3.1rem}
.stButton>button[kind="primary"]:hover{background:#75edc7;color:#061710}
div[data-testid="stAlert"]{border-radius:14px}
[data-testid="stDataFrame"]{border:1px solid #263d4e;border-radius:12px;overflow:hidden}
footer{visibility:hidden}
</style>
<div class="hero"><div class="eyebrow">Quant research workspace</div>
<h1>Multi-Market Signal Lab</h1>
<p>Long/short research across digital assets, FX and equities, with chronological model testing.</p>
<div style="margin-top:.8rem"><span class="pill">DAILY OHLC</span><span class="pill">RANDOM FOREST</span><span class="pill">OUT-OF-SAMPLE</span><span class="pill">NO AUTO-TRADING</span></div></div>
""", unsafe_allow_html=True)
st.warning("Research only — not financial advice. Model scores are not calibrated probabilities. Backtests are simplified and do not guarantee future results. No broker connection or order execution.")

# Live crypto quotes are streamed independently from the slower historical backtest.
LIVE_SYMBOLS = ("BTC", "ETH", "SOL", "BNB", "XRP")

@st.cache_resource
def shared_binance_feed():
    feed = BinanceTickerFeed(LIVE_SYMBOLS)
    feed.start()
    return feed

st.markdown("### 🔴 Live crypto market")
st.caption("Public Binance spot ticker stream · updates independently of historical downloads · USDT pairs shown as USD reference quotes")

@st.fragment(run_every="3s")
def render_live_crypto():
    feed = shared_binance_feed()
    rows, candles, connected, last_message = feed.snapshot()
    status_col, time_col = st.columns([1, 3])
    status_col.markdown("🟢 **STREAM CONNECTED**" if connected else "🟠 **CONNECTING / RECONNECTING**")
    if last_message:
        import datetime
        time_col.caption("Last market update: " + datetime.datetime.fromtimestamp(last_message, datetime.timezone.utc).strftime("%H:%M:%S UTC"))
    if rows:
        live_df = pd.DataFrame(rows)
        live_df["24h Change %"] = live_df["24h Change %"].map(lambda v: f"{v:+.2f}%")
        live_df["Price"] = live_df["Price"].map(lambda v: f"${v:,.6f}" if v < 1 else f"${v:,.2f}")
        live_df["24h High"] = live_df["24h High"].map(lambda v: f"${v:,.6f}" if v < 1 else f"${v:,.2f}")
        live_df["24h Low"] = live_df["24h Low"].map(lambda v: f"${v:,.6f}" if v < 1 else f"${v:,.2f}")
        live_df["24h Quote Volume"] = live_df["24h Quote Volume"].map(lambda v: f"${v:,.0f}")
        st.dataframe(live_df.drop(columns=["Updated"]), use_container_width=True, hide_index=True)
    else:
        st.info("Waiting for the first Binance market message. Historical research remains available if the live stream is temporarily unavailable.")
    if candles:
        st.caption("Live 1-minute candles · current candle updates until the minute closes")
        candle_df = pd.DataFrame(candles)
        candle_df["Closed"] = candle_df["Closed"].map({True: "Closed", False: "Forming"})
        st.dataframe(candle_df.drop(columns=["Updated"]), use_container_width=True, hide_index=True)

render_live_crypto()


WATCHLISTS={"Crypto":["BTC-USD","ETH-USD","SOL-USD","BNB-USD","XRP-USD"],"Forex":["EURUSD=X","GBPUSD=X","USDJPY=X","AUDUSD=X","EURGBP=X"],"Stocks / ETFs":["SPY","QQQ","IWM","GLD","AAPL","MSFT","NVDA"]}
with st.sidebar:
    st.markdown("## ⚙️ Research controls")
    capital=st.number_input("Starting capital (£ equivalent)",50.0,100000.0,500.0,50.0)
    risk=st.select_slider("Risk budget / trade",options=[.0025,.005,.0075,.01],value=.005,format_func=lambda v:f"{v*100:.2f}% · £{capital*v:.2f}")
    period=st.selectbox("History window",["1y","2y","5y","10y","max"],index=2)
    quick_test=st.checkbox("Quick test · analyse first selected ticker only",value=False,help="Great for tuning a strategy. Cached price data is reused for six hours.")
    horizon=st.selectbox("Holding horizon",[3,5,10],index=1,format_func=lambda v:f"{v} trading days")
    cost_bps=st.slider("Estimated cost per side (bps)",0,50,10)
    threshold=st.slider("Minimum model score",.40,.80,.55,.01)
    st.divider()
    st.caption("70/30 chronological split · No random shuffle · Daily bars")

st.markdown('<div class="section-head">01 · Select markets</div>',unsafe_allow_html=True)
groups=st.multiselect("Market groups",list(WATCHLISTS),default=["Crypto"])
symbols=[s for group in groups for s in WATCHLISTS[group]]
custom=st.text_input("Add Yahoo Finance tickers",placeholder="e.g. LTC-USD, EURJPY=X, TSLA")
if custom.strip(): symbols.extend(s.strip().upper() for s in custom.split(",") if s.strip())
symbols=list(dict.fromkeys(symbols))
if quick_test and symbols:
    symbols=symbols[:1]
col1,col2=st.columns([3,1])
col1.caption(f"{len(symbols)} instruments selected · Binance crypto / Yahoo other markets · SQLite disk cache + 6-hour session cache")
col2.caption("Quick test" if quick_test else "Full market scan")
run=st.button("▶  RUN MARKET RESEARCH",type="primary",use_container_width=True,disabled=not symbols)
trend_run=st.button("📈  TEST MARKET-AWARE STRATEGY",use_container_width=True,disabled=not symbols)

if run:
    progress=st.progress(0,text="Downloading market data in batches…")
    status=st.empty()
    data_frames,download_errors=cached_market_data(tuple(symbols),period)
    if not data_frames:
        st.error("No market data was returned. Yahoo Finance may be rate-limiting this server. Wait a few minutes and retry; no signals have been generated.")
        st.session_state["signals"]=pd.DataFrame()
        st.session_state["metrics"]=pd.DataFrame()
        st.session_state["trades"]=pd.DataFrame()
        st.session_state["errors"]=pd.DataFrame([{"Symbol":k,"Stage":"Download","Error":v} for k,v in download_errors.items()])
    else:
        signal_rows,metric_rows,trade_frames=[],[],[]
        errors=[{"Symbol":k,"Stage":"Download","Error":v[:350]} for k,v in download_errors.items()]
        total=len(data_frames)
        for idx,(symbol,raw) in enumerate(data_frames.items(),start=1):
            status.info(f"Analysing {symbol} · {idx}/{total}")
            try:
                features,model,holdout,ml=fit_and_evaluate(raw,horizon=horizon,cost_bps=2*cost_bps)
                trades,bt=simple_holdout_backtest(holdout,initial_capital=capital,risk_fraction=risk,min_probability=threshold,cost_bps=cost_bps,horizon=horizon)
                latest=features.loc[features.FeaturesReady].iloc[-1]
                signal=create_signal(latest,model,threshold)
                signal.update({"Symbol":symbol,"AsOf":str(features.index[-1].date()),"LatestClose":float(latest.Close),"DataBars":int(len(raw)),"DataStart":str(raw.index.min().date()),"DataEnd":str(raw.index.max().date())})
                signal_rows.append(signal)
                metric_rows.append({"Symbol":symbol,**ml,**bt})
                if not trades.empty:
                    trades.insert(0,"Symbol",symbol);trade_frames.append(trades)
            except Exception as exc:
                errors.append({"Symbol":symbol,"Stage":"Model","Error":str(exc)[:350]})
            progress.progress(idx/total,text=f"Modelled {idx}/{total} downloaded instruments")
        st.session_state["signals"]=pd.DataFrame(signal_rows)
        st.session_state["metrics"]=pd.DataFrame(metric_rows)
        st.session_state["trades"]=pd.concat(trade_frames,ignore_index=True) if trade_frames else pd.DataFrame()
        st.session_state["errors"]=pd.DataFrame(errors)
        st.session_state["run_at"]=pd.Timestamp.now(tz="UTC").strftime("%Y-%m-%d %H:%M UTC")
        st.session_state["downloaded_count"]=len(data_frames)
        status.success(f"Finished · {len(signal_rows)} instruments analysed · {len(errors)} errors")
    progress.empty()


if trend_run:
    with st.spinner("Running the historical trend-following test…"):
        trend_symbols=list(dict.fromkeys(symbols + (["BTC-USD"] if any(s in WATCHLISTS["Crypto"] for s in symbols) else [])))
        trend_frames,trend_errors=cached_market_data(tuple(trend_symbols),period)
        summaries=[]
        curves={}
        crypto_symbols=set(WATCHLISTS["Crypto"])
        btc_benchmark=trend_frames.get("BTC-USD")
        for ticker,frame in trend_frames.items():
            if ticker == "BTC-USD" and len(trend_frames) > 1 and ticker not in symbols:
                continue
            try:
                market_type="crypto" if ticker in crypto_symbols else "other"
                curve,summary=backtest_market_aware(frame,benchmark=btc_benchmark,market=market_type,initial_capital=capital,cost_bps_per_side=cost_bps)
                summary["Symbol"]=ticker
                summaries.append(summary)
                curves[ticker]=curve[["Equity","BuyHoldEquity"]]
            except Exception as exc:
                trend_errors[ticker]=str(exc)
        st.session_state["trend_summaries"]=pd.DataFrame(summaries)
        st.session_state["trend_curves"]=curves
        st.session_state["trend_errors"]=trend_errors

if "trend_summaries" in st.session_state:
    st.markdown('<div class="section-head">03 · Evidence-based strategy test</div>',unsafe_allow_html=True)
    trend_table=st.session_state["trend_summaries"]
    if not trend_table.empty:
        st.caption("Market-aware rules: crypto uses BTC UP-UP regime plus coin momentum and trend; other instruments use 12-month momentum plus a 200-day trend filter. Long/cash, lagged signals and transaction costs included.")
        show=["Symbol","Strategy_CAGR","BuyHold_CAGR","Strategy_TotalReturnPct","BuyHold_TotalReturnPct","Strategy_Sharpe","Strategy_MaxDrawdownPct","BuyHold_MaxDrawdownPct","ExposurePct","Entries","Exits","Bars"]
        st.dataframe(trend_table[[c for c in show if c in trend_table]],use_container_width=True,hide_index=True)
        selected=st.selectbox("Equity curve",list(st.session_state["trend_curves"]),key="trend_curve_symbol")
        st.line_chart(st.session_state["trend_curves"][selected],use_container_width=True)
        st.download_button("Download trend strategy results",trend_table.to_csv(index=False),"trend_strategy_results.csv","text/csv")
    else:
        st.error("No trend strategy backtests completed. Check the data errors.")
    if st.session_state.get("trend_errors"):
        st.caption("Data/model errors: "+str(st.session_state["trend_errors"]))

if "signals" in st.session_state:
    signals=st.session_state["signals"];metrics=st.session_state["metrics"]
    st.markdown('<div class="section-head">02 · Research results</div>',unsafe_allow_html=True)
    st.caption(f"Completed: {st.session_state.get('run_at','current run')} · {st.session_state.get('downloaded_count',0)} tickers downloaded")
    if not signals.empty:
        a,b,c,d=st.columns(4)
        a.metric("Analysed",len(signals))
        b.metric("Long candidates",int((signals.Signal=="LONG_CANDIDATE").sum()))
        c.metric("Short candidates",int((signals.Signal=="SHORT_CANDIDATE").sum()))
        d.metric("No trade / other",int((~signals.Signal.isin(["LONG_CANDIDATE","SHORT_CANDIDATE"])).sum()))
        tabs=st.tabs(["Signals","Backtest","Trade log","Downloads"])
        with tabs[0]:
            cols=["Symbol","AsOf","Signal","LatestClose","P_long","P_short","P_neutral","Stop","Target_2R","RSI14"]
            st.dataframe(signals[[c for c in cols if c in signals]],use_container_width=True,hide_index=True)
        with tabs[1]:
            if not metrics.empty:
                x1,x2,x3=st.columns(3)
                x1.metric("Holdout trades",int(metrics.Trades.sum()))
                x2.metric("Mean per-symbol return",f"{metrics.TotalReturnPct.mean():.2f}%")
                x3.metric("Mean balanced accuracy",f"{metrics.balanced_accuracy.mean()*100:.1f}%")
                view=["Symbol","train_start","train_end","test_start","test_end","Trades","WinRatePct","ProfitFactor","TotalReturnPct","MaxDrawdownPct","balanced_accuracy"]
                st.dataframe(metrics[view],use_container_width=True,hide_index=True)
                st.info("Each ticker is simulated as a separate account. These are not combined portfolio returns.")
        with tabs[2]:
            trades=st.session_state["trades"]
            if trades.empty: st.info("No qualifying trades in the holdout period.")
            else: st.dataframe(trades,use_container_width=True,hide_index=True)
        with tabs[3]:
            st.download_button("Download signals CSV",signals.to_csv(index=False),"latest_signals.csv","text/csv")
            if not metrics.empty: st.download_button("Download backtest CSV",metrics.to_csv(index=False),"holdout_metrics.csv","text/csv")
            trades=st.session_state["trades"]
            if not trades.empty: st.download_button("Download trade log CSV",trades.to_csv(index=False),"holdout_trades.csv","text/csv")
    else:
        st.error("No instruments completed modelling. Review the errors below; no signals are available.")
    errors=st.session_state["errors"]
    if not errors.empty:
        with st.expander(f"⚠️ Instruments with errors ({len(errors)})",expanded=True):
            st.dataframe(errors,use_container_width=True,hide_index=True)

with st.expander("Model, execution assumptions & limitations"):
    st.markdown("""
    **Model:** Random Forest using lagged returns, EMA gaps, RSI, ATR, candle range, volume z-score and prior breakout/breakdown features. Scores are not calibrated probabilities.

    **Timing:** Labels use next-session open to the open after the holding horizon. A chronological 70/30 split evaluates later observations without random shuffling.

    **Simulation:** Non-overlapping positions, next-open entry, horizon-open exit, estimated costs, 2-ATR risk sizing and a 95% notional cap. It omits intraday stop fills, variable spreads, market impact, borrow availability/fees, funding, taxes, dividends, FX conversion, correlations and broker minimums.

    **Data:** Yahoo Finance daily adjusted OHLC is downloaded in multi-symbol batches. Data may be delayed, incomplete, adjusted or unavailable. Confirm prices and costs with your broker.

    **Risk:** Each ticker is simulated as a separate account. A 0.5% risk setting on £500 is £2.50 before gaps and slippage. Short selling can lose more than initial margin. Backtests do not establish a durable edge; paper-trade prospectively.
    """)
st.caption("Multi-Market Signal Lab · Research only · No broker credentials, private keys or automatic orders")
