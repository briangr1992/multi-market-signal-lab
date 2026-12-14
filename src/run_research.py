"""Command-line real-data research runner. Writes CSVs under outputs/."""
from pathlib import Path
import argparse
import pandas as pd
import yfinance as yf
from strategy import fit_and_evaluate, create_signal, simple_holdout_backtest

WATCHLIST = [
    "BTC-USD", "ETH-USD", "SOL-USD", "EURUSD=X", "GBPUSD=X", "USDJPY=X",
    "SPY", "QQQ", "IWM", "GLD", "AAPL", "MSFT", "NVDA",
]

def download(symbol: str, period: str) -> pd.DataFrame:
    data = yf.download(symbol, period=period, interval="1d", auto_adjust=True, progress=False, threads=False)
    if data is None or data.empty:
        raise ValueError("No price data returned by Yahoo Finance")
    if isinstance(data.columns, pd.MultiIndex):
        data.columns = data.columns.get_level_values(0)
    return data[[c for c in ["Open", "High", "Low", "Close", "Volume"] if c in data.columns]].dropna()

def main():
    parser = argparse.ArgumentParser(description="Real-data multi-market ML signal research")
    parser.add_argument("--period", default="10y", choices=["5y", "10y", "max"])
    parser.add_argument("--capital", type=float, default=500)
    parser.add_argument("--risk", type=float, default=0.005)
    parser.add_argument("--horizon", type=int, default=5, choices=[3, 5, 10])
    parser.add_argument("--cost-bps", type=float, default=10, help="Estimated one-way cost in basis points")
    parser.add_argument("--symbols", nargs="*", default=WATCHLIST)
    args = parser.parse_args()
    out_dir = Path(__file__).resolve().parents[1] / "outputs"
    out_dir.mkdir(exist_ok=True)
    signals, metrics, trades_all, errors = [], [], [], []
    for symbol in args.symbols:
        try:
            prices = download(symbol, args.period)
            features, model, holdout, ml = fit_and_evaluate(prices, args.horizon, args.cost_bps * 2)
            trades, bt = simple_holdout_backtest(holdout, args.capital, args.risk, 0.55, args.cost_bps, args.horizon)
            latest = features.loc[features.FeaturesReady].iloc[-1]
            signal = create_signal(latest, model)
            signals.append({"Symbol": symbol, "AsOf": str(features.index[-1].date()), **signal})
            metrics.append({"Symbol": symbol, **ml, **bt})
            if not trades.empty:
                trades.insert(0, "Symbol", symbol)
                trades_all.append(trades)
            print(f"{symbol}: {signal['Signal']} | holdout return {bt['TotalReturnPct']:.2f}% | {bt['Trades']} trades")
        except Exception as exc:
            errors.append({"Symbol": symbol, "Error": str(exc)})
            print(f"SKIP {symbol}: {exc}")
    pd.DataFrame(signals).to_csv(out_dir / "latest_signals.csv", index=False)
    pd.DataFrame(metrics).to_csv(out_dir / "holdout_metrics.csv", index=False)
    pd.concat(trades_all, ignore_index=True).to_csv(out_dir / "holdout_trades.csv", index=False) if trades_all else None
    pd.DataFrame(errors).to_csv(out_dir / "skipped_symbols.csv", index=False)
    print(f"\nCSV files saved in {out_dir}")
    print("Each symbol is evaluated as a separate account, not as one combined portfolio.")

if __name__ == "__main__":
    main()
