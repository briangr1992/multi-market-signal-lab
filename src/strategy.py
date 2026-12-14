"""Multi-market ML signal research. No broker integration or order execution."""
from __future__ import annotations

import numpy as np
import pandas as pd

FEATURES = [
    "ret1", "ret5", "ret20", "ema20_gap", "ema50_gap", "ema200_gap",
    "rsi14", "atr_pct", "range_pct", "volume_z", "breakout20", "breakdown20",
]


def _clean_ohlcv(df: pd.DataFrame) -> pd.DataFrame:
    required = {"Open", "High", "Low", "Close"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Missing OHLC columns: {sorted(missing)}")
    x = df.copy().sort_index()
    x = x[~x.index.duplicated(keep="last")]
    for col in required | ({"Volume"} if "Volume" in x.columns else set()):
        x[col] = pd.to_numeric(x[col], errors="coerce")
    x = x.dropna(subset=list(required))
    x = x[(x[["Open", "High", "Low", "Close"]] > 0).all(axis=1)]
    if "Volume" not in x:
        x["Volume"] = 0.0
    return x


def indicators(df: pd.DataFrame) -> pd.DataFrame:
    x = _clean_ohlcv(df)
    close, high, low = x.Close, x.High, x.Low
    prev_close = close.shift(1)
    true_range = pd.concat(
        [(high - low), (high - prev_close).abs(), (low - prev_close).abs()], axis=1
    ).max(axis=1)
    x["ATR14"] = true_range.rolling(14, min_periods=14).mean()
    for n in (20, 50, 200):
        x[f"EMA{n}"] = close.ewm(span=n, adjust=False, min_periods=n).mean()
        x[f"ema{n}_gap"] = close / x[f"EMA{n}"] - 1
    delta = close.diff()
    avg_gain = delta.clip(lower=0).ewm(alpha=1 / 14, adjust=False, min_periods=14).mean()
    avg_loss = (-delta.clip(upper=0)).ewm(alpha=1 / 14, adjust=False, min_periods=14).mean()
    rs = avg_gain / avg_loss.replace(0, np.nan)
    x["rsi14"] = 100 - 100 / (1 + rs)
    x["rsi14"] = x["rsi14"].fillna(100.0).where(avg_loss.eq(0), x["rsi14"])
    x["ret1"] = close.pct_change(1)
    x["ret5"] = close.pct_change(5)
    x["ret20"] = close.pct_change(20)
    x["atr_pct"] = x.ATR14 / close
    x["range_pct"] = (high - low) / close
    vol = x.Volume.fillna(0)
    vol_mean, vol_std = vol.rolling(20).mean(), vol.rolling(20).std()
    x["volume_z"] = ((vol - vol_mean) / vol_std.replace(0, np.nan)).replace([np.inf, -np.inf], np.nan).fillna(0)
    prior_high = high.shift(1).rolling(20, min_periods=20).max()
    prior_low = low.shift(1).rolling(20, min_periods=20).min()
    x["PriorHigh20"], x["PriorLow20"] = prior_high, prior_low
    x["breakout20"] = close / prior_high - 1
    x["breakdown20"] = close / prior_low - 1
    x[FEATURES] = x[FEATURES].replace([np.inf, -np.inf], np.nan)
    x["FeaturesReady"] = x[FEATURES].notna().all(axis=1) & x.ATR14.notna()
    return x


def make_dataset(df: pd.DataFrame, horizon: int = 5, round_trip_cost_bps: float = 20.0):
    """Create labels from next-open to future-open returns to avoid same-close fills."""
    if horizon < 1:
        raise ValueError("horizon must be at least 1")
    x = indicators(df)
    entry_open = x.Open.shift(-1)
    exit_open = x.Open.shift(-(horizon + 1))
    future_return = exit_open / entry_open - 1
    cost = round_trip_cost_bps / 10000.0
    x["Target"] = np.select(
        [future_return > cost, future_return < -cost], [1, -1], default=0
    ).astype(float)
    x.loc[x.index[-(horizon + 1):], "Target"] = np.nan
    columns = FEATURES + ["Target", "Close", "Open", "ATR14"]
    ds = x.loc[x.FeaturesReady, columns].dropna()
    return x, ds


def fit_and_evaluate(
    df: pd.DataFrame, horizon: int = 5, cost_bps: float = 20.0, min_train: int = 250
):
    """Chronological holdout. Final deploy model is fit only after holdout evaluation."""
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.metrics import accuracy_score, balanced_accuracy_score, classification_report

    x, ds = make_dataset(df, horizon=horizon, round_trip_cost_bps=cost_bps)
    if len(ds) < min_train + 50:
        raise ValueError(
            f"Need at least {min_train + 50} usable labelled rows; got {len(ds)}. "
            "Choose a longer daily history."
        )
    split = int(len(ds) * 0.70)
    train, test = ds.iloc[:split], ds.iloc[split:]
    if train.Target.nunique() < 2:
        raise ValueError("Training history contains fewer than two outcome classes.")

    def new_model():
        return RandomForestClassifier(
            n_estimators=250, max_depth=6, min_samples_leaf=8,
            class_weight="balanced_subsample", random_state=42,
            n_jobs=-1, max_features="sqrt",
        )

    holdout_model = new_model()
    holdout_model.fit(train[FEATURES], train.Target.astype(int))
    pred = holdout_model.predict(test[FEATURES])
    probs = holdout_model.predict_proba(test[FEATURES])
    classes = list(holdout_model.classes_)
    out = test.copy()
    out["Prediction"] = pred
    for cls, name in [(-1, "P_short"), (0, "P_neutral"), (1, "P_long")]:
        out[name] = probs[:, classes.index(cls)] if cls in classes else 0.0

    # Refit on all labelled history for the current signal only after scoring holdout.
    final_model = new_model()
    final_model.fit(ds[FEATURES], ds.Target.astype(int))
    metrics = {
        "rows": int(len(ds)), "train_rows": int(len(train)), "test_rows": int(len(test)),
        "accuracy": float(accuracy_score(test.Target.astype(int), pred)),
        "balanced_accuracy": float(balanced_accuracy_score(test.Target.astype(int), pred)),
        "train_start": str(train.index.min().date()), "train_end": str(train.index.max().date()),
        "test_start": str(test.index.min().date()), "test_end": str(test.index.max().date()),
        "class_report": classification_report(
            test.Target.astype(int), pred, output_dict=True, zero_division=0
        ),
    }
    return x, final_model, out, metrics


def create_signal(feature_row: pd.Series, model, min_probability: float = 0.55) -> dict:
    if not bool(feature_row.get("FeaturesReady", False)):
        return {"Signal": "INSUFFICIENT_DATA", "Reason": "Not enough clean indicator history."}
    probabilities = model.predict_proba(feature_row[FEATURES].to_frame().T)[0]
    classes = list(model.classes_)
    p = {c: float(probabilities[classes.index(c)]) if c in classes else 0.0 for c in (-1, 0, 1)}
    direction = max((-1, 1), key=lambda side: p[side])
    if p[direction] < min_probability or p[direction] <= p[0]:
        signal = "NO_TRADE"
    else:
        signal = "SHORT_CANDIDATE" if direction == -1 else "LONG_CANDIDATE"
    close, atr = float(feature_row.Close), float(feature_row.ATR14)
    stop_distance = 2 * atr
    return {
        "Signal": signal, "Close": close,
        "P_short": p[-1], "P_neutral": p[0], "P_long": p[1],
        "Stop": close + stop_distance if direction == -1 else close - stop_distance,
        "Target_2R": close - 2 * stop_distance if direction == -1 else close + 2 * stop_distance,
        "ATR14": atr, "RSI14": float(feature_row.rsi14),
        "Reason": "Model scores are not calibrated probabilities and are not guarantees.",
    }


def simple_holdout_backtest(
    predictions: pd.DataFrame, initial_capital: float = 500,
    risk_fraction: float = 0.005, min_probability: float = 0.55,
    cost_bps: float = 10, horizon: int = 5,
):
    """Non-overlapping next-open/future-open holdout simulation; simplified fill model."""
    if initial_capital <= 0 or not 0 < risk_fraction <= 0.02:
        raise ValueError("Capital must be positive and risk fraction must be <= 2%.")
    x = predictions.copy()
    equity, trades, i = float(initial_capital), [], 0
    round_trip_cost = 2 * cost_bps / 10000.0
    while i < len(x) - horizon - 1:
        row = x.iloc[i]
        p_long, p_short, p_neutral = (float(row.get(k, 0.0)) for k in ("P_long", "P_short", "P_neutral"))
        best = max(p_long, p_short)
        if best < min_probability or best <= p_neutral:
            i += 1
            continue
        side = 1 if p_long > p_short else -1
        entry, exit_price = float(x.iloc[i + 1].Open), float(x.iloc[i + horizon + 1].Open)
        atr_pct = float(row.get("atr_pct", np.nan))
        if not np.isfinite(entry) or entry <= 0 or not np.isfinite(exit_price) or not np.isfinite(atr_pct) or atr_pct <= 0:
            i += 1
            continue
        risk_cash = equity * risk_fraction
        # 2 ATR stop distance; cap gross exposure at 95% of current equity.
        notional = min(risk_cash / (2 * atr_pct), equity * 0.95)
        gross_return = side * (exit_price / entry - 1)
        net_return = gross_return - round_trip_cost
        pnl = notional * net_return
        equity = max(0.0, equity + pnl)
        trades.append({
            "SignalDate": x.index[i], "EntryDate": x.index[i + 1],
            "ExitDate": x.index[i + horizon + 1], "Side": "LONG" if side == 1 else "SHORT",
            "Entry": entry, "Exit": exit_price, "Notional": notional,
            "GrossReturnPct": gross_return * 100, "NetReturnPct": net_return * 100,
            "PnL": pnl, "Equity": equity,
        })
        i += horizon + 1
    t = pd.DataFrame(trades)
    if len(t):
        wins = t.PnL > 0
        gross_profit = float(t.loc[wins, "PnL"].sum())
        gross_loss = float(abs(t.loc[~wins, "PnL"].sum()))
        peak = pd.Series([initial_capital] + t.Equity.tolist()).cummax()
        values = pd.Series([initial_capital] + t.Equity.tolist())
        max_dd = float((values / peak - 1).min() * 100)
        pf = gross_profit / gross_loss if gross_loss > 0 else (float("inf") if gross_profit > 0 else 0.0)
        win_rate = float(wins.mean() * 100)
    else:
        max_dd, pf, win_rate = 0.0, 0.0, 0.0
    summary = {
        "InitialCapital": float(initial_capital), "FinalEquity": float(equity),
        "TotalReturnPct": (equity / initial_capital - 1) * 100,
        "Trades": int(len(t)), "WinRatePct": win_rate,
        "ProfitFactor": float(pf), "MaxDrawdownPct": max_dd,
        "CostAssumptionBpsPerSide": float(cost_bps), "HoldingBars": int(horizon),
    }
    return t, summary
