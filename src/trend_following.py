"""Evidence-based time-series momentum benchmark (long/cash daily proxy).

The academic literature studies diversified futures/forwards, often with volatility
scaling. This implementation is a transparent single-asset long/cash proxy, not
an exact replication of those portfolios.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def backtest_12m_momentum(
    prices: pd.DataFrame,
    initial_capital: float = 500.0,
    cost_bps_per_side: float = 10.0,
    lookback: int = 252,
) -> tuple[pd.DataFrame, dict]:
    required = {"Open", "High", "Low", "Close"}
    missing = required - set(prices.columns)
    if missing:
        raise ValueError(f"Missing OHLC columns: {sorted(missing)}")
    if initial_capital <= 0 or cost_bps_per_side < 0 or lookback < 20:
        raise ValueError("Invalid capital, transaction cost or lookback.")

    x = prices.copy().sort_index()
    x = x[~x.index.duplicated(keep="last")]
    close = pd.to_numeric(x["Close"], errors="coerce")
    x = x.loc[close.notna() & (close > 0)].copy()
    close = pd.to_numeric(x["Close"], errors="coerce")

    # Signal is computed using information available at the prior close.
    momentum = close.pct_change(lookback).shift(1)
    position = (momentum > 0).astype(float)
    asset_return = close.pct_change().fillna(0.0)
    turnover = position.diff().abs().fillna(position.abs())
    costs = turnover * (cost_bps_per_side / 10000.0)
    strategy_return = position * asset_return - costs
    benchmark_return = asset_return.copy()
    benchmark_turnover = pd.Series(0.0, index=x.index)
    if len(benchmark_turnover):
        benchmark_turnover.iloc[0] = 1.0
    benchmark_return = benchmark_return - benchmark_turnover * (cost_bps_per_side / 10000.0)

    x["Momentum12M"] = momentum
    x["Position"] = position
    x["AssetReturn"] = asset_return
    x["StrategyReturn"] = strategy_return
    x["Equity"] = initial_capital * (1 + strategy_return).cumprod()
    x["BuyHoldEquity"] = initial_capital * (1 + benchmark_return).cumprod()

    def stats(returns: pd.Series, equity: pd.Series) -> dict:
        returns = returns.dropna()
        if len(returns) < 2:
            return {"TotalReturnPct": 0.0, "CAGR": 0.0, "Sharpe": 0.0, "MaxDrawdownPct": 0.0}
        years = len(returns) / 252.0
        ending = float(equity.iloc[-1])
        cagr = ((ending / initial_capital) ** (1 / years) - 1) * 100 if years > 0 and ending > 0 else -100.0
        vol = float(returns.std(ddof=1) * np.sqrt(252))
        sharpe = float(returns.mean() * 252 / vol) if vol > 0 else 0.0
        peak = equity.cummax()
        drawdown = float((equity / peak - 1).min() * 100)
        return {
            "TotalReturnPct": (ending / initial_capital - 1) * 100,
            "CAGR": cagr,
            "Sharpe": sharpe,
            "MaxDrawdownPct": drawdown,
        }

    strategy_stats = stats(x["StrategyReturn"], x["Equity"])
    benchmark_stats = stats(benchmark_return, x["BuyHoldEquity"])
    entries = (position.diff().fillna(position) > 0)
    exits = (position.diff().fillna(0) < 0)
    summary = {
        "Strategy": "12-month time-series momentum (long/cash)",
        **{f"Strategy_{k}": v for k, v in strategy_stats.items()},
        **{f"BuyHold_{k}": v for k, v in benchmark_stats.items()},
        "ExposurePct": float(position.mean() * 100),
        "Entries": int(entries.sum()),
        "Exits": int(exits.sum()),
        "LookbackDays": int(lookback),
        "CostBpsPerSide": float(cost_bps_per_side),
        "Bars": int(len(x)),
        "Start": str(x.index.min().date()),
        "End": str(x.index.max().date()),
    }
    return x, summary
