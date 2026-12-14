import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import numpy as np
import pandas as pd
import pytest
from strategy import indicators, make_dataset, fit_and_evaluate, simple_holdout_backtest, FEATURES


def sample_data(n=1000):
    rng = np.random.default_rng(17)
    noise = rng.normal(0, 0.009, n)
    returns = 0.00015 + 0.12 * np.roll(noise, 1) + noise
    close = 100 * np.exp(np.cumsum(returns))
    op = close * (1 + rng.normal(0, 0.001, n))
    high = np.maximum(op, close) * (1 + rng.uniform(0.001, 0.012, n))
    low = np.minimum(op, close) * (1 - rng.uniform(0.001, 0.012, n))
    vol = rng.integers(1000, 100000, n)
    return pd.DataFrame({"Open": op, "High": high, "Low": low, "Close": close, "Volume": vol}, index=pd.bdate_range("2018-01-01", periods=n))


def test_indicators_and_features():
    x = indicators(sample_data())
    assert set(FEATURES).issubset(x.columns)
    assert x.FeaturesReady.any()


def test_breakout_features_use_previous_bars_only():
    df = sample_data(); x = indicators(df); i = 250
    assert np.isclose(x.PriorHigh20.iloc[i], df.High.iloc[i-20:i].max())
    assert np.isclose(x.PriorLow20.iloc[i], df.Low.iloc[i-20:i].min())


def test_labels_use_next_open_not_signal_close():
    df = sample_data(); _, ds = make_dataset(df, horizon=5, round_trip_cost_bps=0)
    i = ds.index[10]
    pos = df.index.get_loc(i)
    future = df.Open.iloc[pos + 6] / df.Open.iloc[pos + 1] - 1
    expected = 1 if future > 0 else (-1 if future < 0 else 0)
    assert int(ds.loc[i, "Target"]) == expected


def test_dataset_drops_unlabelled_tail():
    x, ds = make_dataset(sample_data(), horizon=5)
    assert ds.Target.notna().all()
    assert ds.index.max() < x.index.max()
    assert set(ds.Target.unique()).issubset({-1, 0, 1})


def test_ml_fit_is_chronological_and_predicts():
    _, model, holdout, metrics = fit_and_evaluate(sample_data(), horizon=5, min_train=250)
    assert metrics["train_end"] < metrics["test_start"]
    assert len(holdout) > 0
    assert {"P_long", "P_short", "P_neutral"}.issubset(holdout.columns)
    assert set(model.classes_).issubset({-1, 0, 1})


def test_backtest_risk_and_metrics_are_finite():
    _, _, holdout, _ = fit_and_evaluate(sample_data(), horizon=5, min_train=250)
    trades, summary = simple_holdout_backtest(holdout, initial_capital=500, risk_fraction=.005, horizon=5)
    assert summary["InitialCapital"] == 500
    assert summary["FinalEquity"] > 0
    assert summary["Trades"] == len(trades)
    assert summary["MaxDrawdownPct"] <= 0


def test_invalid_ohlc_rejected():
    with pytest.raises(ValueError):
        indicators(pd.DataFrame({"Close": [1, 2]}))
