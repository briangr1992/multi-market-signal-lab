"""Market-aware trend strategy with predeclared asset-class rules.

Crypto: weekly 13-week trend is allowed only when BTC has positive 13-week
returns in two consecutive weekly observations (UP-UP proxy); each coin must
also have positive 13-week momentum and trade above its 26-week average.
Other liquid markets: 12-month momentum plus a 200-day trend filter.

Long/cash proxy only. No parameter is selected by maximising the full-sample
backtest; these are literature-informed starting rules to validate out of sample.
"""
from __future__ import annotations
import numpy as np
import pandas as pd


def backtest_market_aware(
    prices: pd.DataFrame,
    benchmark: pd.DataFrame | None = None,
    market: str = "other",
    initial_capital: float = 500.0,
    cost_bps_per_side: float = 10.0,
) -> tuple[pd.DataFrame, dict]:
    required = {"Open", "High", "Low", "Close"}
    if required - set(prices.columns):
        raise ValueError(f"Missing OHLC columns: {sorted(required - set(prices.columns))}")
    if initial_capital <= 0 or cost_bps_per_side < 0:
        raise ValueError("Invalid capital or transaction costs.")
    x = prices.copy().sort_index()
    x = x[~x.index.duplicated(keep="last")]
    close = pd.to_numeric(x.Close, errors="coerce")
    x = x.loc[close.notna() & (close > 0)].copy()
    close = x.Close.astype(float)
    if market == "crypto":
        weekly = close.resample("W-FRI").last().dropna()
        asset_mom = weekly.pct_change(13)
        asset_trend = weekly / weekly.rolling(26).mean() - 1
        if benchmark is None or "Close" not in benchmark:
            raise ValueError("Crypto regime filter requires BTC benchmark history.")
        btc = benchmark.Close.astype(float).sort_index().resample("W-FRI").last().dropna()
        btc_mom = btc.pct_change(13)
        # UP-UP proxy: BTC positive 13-week return in two consecutive weeks.
        btc_up = (btc_mom > 0) & (btc_mom.shift(1) > 0)
        weekly_signal = ((asset_mom > 0) & (asset_trend > 0) & btc_up.reindex(weekly.index).fillna(False)).astype(float)
        # Shift one full week: today's position uses only the previous completed week's signal.
        daily_signal = weekly_signal.shift(1).reindex(x.index, method="ffill").fillna(0.0)
        strategy_name = "Crypto UP-UP regime + 13-week momentum + 26-week trend"
        lookback = 13
    else:
        momentum = close.pct_change(252)
        trend = close / close.rolling(200).mean() - 1
        daily_signal = ((momentum.shift(1) > 0) & (trend.shift(1) > 0)).astype(float)
        strategy_name = "12-month time-series momentum + 200-day trend filter"
        lookback = 252

    asset_returns = close.pct_change().fillna(0.0)
    turnover = daily_signal.diff().abs().fillna(daily_signal.abs())
    costs = turnover * cost_bps_per_side / 10000.0
    strat_returns = daily_signal * asset_returns - costs
    bh_cost = pd.Series(0.0, index=x.index)
    if len(bh_cost):
        bh_cost.iloc[0] = cost_bps_per_side / 10000.0
    bh_returns = asset_returns - bh_cost
    x["Signal"] = daily_signal
    x["AssetReturn"] = asset_returns
    x["StrategyReturn"] = strat_returns
    x["Equity"] = initial_capital * (1 + strat_returns).cumprod()
    x["BuyHoldEquity"] = initial_capital * (1 + bh_returns).cumprod()

    def measure(r, eq):
        years = len(r) / 252.0
        end = float(eq.iloc[-1])
        cagr = ((end / initial_capital) ** (1 / years) - 1) * 100 if years and end > 0 else -100.0
        vol = float(r.std(ddof=1) * np.sqrt(252)) if len(r) > 1 else 0.0
        sharpe = float(r.mean() * 252 / vol) if vol > 0 else 0.0
        dd = float((eq / eq.cummax() - 1).min() * 100)
        return {"CAGR": cagr, "TotalReturnPct": (end / initial_capital - 1) * 100,
                "Sharpe": sharpe, "MaxDrawdownPct": dd}

    a, b = measure(strat_returns, x.Equity), measure(bh_returns, x.BuyHoldEquity)
    summary = {"Strategy": strategy_name, **{f"Strategy_{k}": v for k,v in a.items()},
               **{f"BuyHold_{k}": v for k,v in b.items()},
               "ExposurePct": float(daily_signal.mean()*100),
               "Entries": int((daily_signal.diff().fillna(daily_signal)>0).sum()),
               "Exits": int((daily_signal.diff().fillna(0)<0).sum()),
               "Lookback": lookback, "CostBpsPerSide": cost_bps_per_side,
               "Bars": len(x), "Start": str(x.index.min().date()), "End": str(x.index.max().date())}
    return x, summary
