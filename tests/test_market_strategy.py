import numpy as np
import pandas as pd

from src.market_strategy import backtest_market_aware


def frame(close, index):
    close = pd.Series(close, index=index, dtype=float)
    return pd.DataFrame({"Open": close, "High": close*1.01, "Low": close*.99, "Close": close})


def test_other_market_strategy_waits_for_200_day_history_and_compares_benchmark():
    idx = pd.bdate_range("2018-01-01", periods=700)
    prices = frame(np.linspace(100, 180, len(idx)), idx)
    result, summary = backtest_market_aware(prices, market="other", cost_bps_per_side=0)
    assert result["Signal"].iloc[199] == 0
    assert "Strategy_CAGR" in summary
    assert "BuyHold_CAGR" in summary


def test_crypto_strategy_requires_btc_benchmark_and_up_up_regime():
    idx = pd.bdate_range("2019-01-01", periods=1000)
    prices = frame(np.linspace(10, 80, len(idx)), idx)
    btc = frame(np.linspace(1000, 30000, len(idx)), idx)
    result, summary = backtest_market_aware(prices, benchmark=btc, market="crypto", cost_bps_per_side=0)
    assert result["Signal"].isin([0.0, 1.0]).all()
    assert "UP-UP regime" in summary["Strategy"]
    with np.testing.assert_raises(ValueError):
        backtest_market_aware(prices, market="crypto")


def test_market_strategy_rejects_missing_ohlc():
    with np.testing.assert_raises(ValueError):
        backtest_market_aware(pd.DataFrame({"Close": [1,2,3]}))
