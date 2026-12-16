import numpy as np
import pandas as pd

from src.trend_following import backtest_12m_momentum


def test_momentum_strategy_uses_only_prior_information():
    idx = pd.bdate_range("2018-01-01", periods=600)
    close = pd.Series(np.linspace(100, 200, len(idx)), index=idx)
    data = pd.DataFrame({"Open": close, "High": close * 1.01, "Low": close * .99, "Close": close})
    result, summary = backtest_12m_momentum(data, cost_bps_per_side=0)
    assert result["Position"].iloc[252] == 0
    assert result["Position"].iloc[253] == 1
    assert summary["Strategy_Strategy" if False else "Strategy_CAGR"] > 0


def test_momentum_strategy_reports_buy_and_hold_comparison():
    idx = pd.bdate_range("2020-01-01", periods=700)
    close = pd.Series(100 + np.sin(np.arange(len(idx)) / 15) * 3 + np.arange(len(idx)) * .02, index=idx)
    data = pd.DataFrame({"Open": close, "High": close * 1.01, "Low": close * .99, "Close": close})
    result, summary = backtest_12m_momentum(data)
    assert "BuyHold_CAGR" in summary
    assert "Strategy_MaxDrawdownPct" in summary
    assert len(result) == len(data)


def test_momentum_rejects_invalid_input():
    with np.testing.assert_raises(ValueError):
        backtest_12m_momentum(pd.DataFrame({"Close": [1, 2, 3]}))
