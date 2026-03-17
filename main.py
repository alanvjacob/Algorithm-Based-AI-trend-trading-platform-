"""
TrendSense AI -- Command Line Interface

Usage:
    python main.py analyze AAPL --start 2024-01-01 --end 2026-03-01
    python main.py backtest TSLA --initial-capital 10000
    python main.py dashboard --port 5000
"""
import sys
import os
import io
import argparse

# Fix Windows console encoding for Unicode output
if sys.platform == "win32":
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
    sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding="utf-8", errors="replace")

# Ensure project root is on sys.path
sys.path.insert(0, os.path.dirname(__file__))

from config.settings import DEFAULT_CONFIG
from data.fetcher import DataFetcher
from core.indicators import IndicatorEngine
from core.model import TrendPredictor
from core.signals import SignalGenerator
from core.backtester import Backtester
from utils.logger import get_logger

log = get_logger("trendsense")


def cmd_analyze(args):
    """Run the full ML analysis pipeline."""
    print(f"\n{'='*60}")
    print(f"  TrendSense AI -- Market Analysis: {args.ticker.upper()}")
    print(f"  Period: {args.start} -> {args.end}")
    print(f"{'='*60}\n")

    # 1. Fetch data
    print("[*] Fetching market data...")
    fetcher = DataFetcher()
    df = fetcher.fetch(ticker=args.ticker.upper(), start=args.start, end=args.end)
    print(f"    [OK] {len(df)} data points loaded\n")

    # 2. Compute indicators
    print("[*] Computing technical indicators...")
    engine = IndicatorEngine()
    df_ind = engine.compute_all(df)
    print(f"    [OK] {len([c for c in df_ind.columns if c not in df.columns])} indicators computed\n")

    # 3. Train model
    print("[*] Training ML trend prediction model...")
    model = TrendPredictor()
    result = model.train(df_ind)
    print(f"    [OK] Model accuracy: {result['accuracy']:.2%}")
    print(f"    [OK] Top features: {', '.join(list(result['feature_importances'].keys())[:5])}\n")

    # 4. Predict
    print("[*] Generating prediction...")
    prediction = model.predict(df_ind)
    print(f"    [OK] Prediction: {prediction['prediction']}")
    print(f"    [OK] Confidence: {prediction['confidence']:.2%}")
    for cls, prob in prediction['probabilities'].items():
        bar = '#' * int(prob * 30)
        print(f"     {cls:>10}: {bar} {prob:.1%}")

    # 5. Signal
    print(f"\n[*] Generating trade signal...")
    sig_gen = SignalGenerator()
    signal = sig_gen.generate(args.ticker.upper(), df_ind, prediction)

    color = {"BUY": "[BUY]", "SELL": "[SELL]", "HOLD": "[HOLD]"}
    print(f"\n{'-'*60}")
    print(f"  {color.get(signal.signal, '')} SIGNAL: {signal.signal}")
    print(f"  Prediction: {signal.prediction} ({signal.confidence:.2%})")
    print(f"  Date: {signal.timestamp}")
    if signal.supporting_indicators:
        print(f"  Confirmations:")
        for ind in signal.supporting_indicators:
            print(f"     * {ind}")
    print(f"{'-'*60}\n")

    if signal.indicator_summary:
        print("  Key Indicators:")
        for k, v in signal.indicator_summary.items():
            print(f"     {k:>15}: {v}")
        print()


def cmd_backtest(args):
    """Run the backtesting engine."""
    print(f"\n{'='*60}")
    print(f"  TrendSense AI -- Backtest: {args.ticker.upper()}")
    print(f"  Period: {args.start} -> {args.end}")
    print(f"  Capital: ${args.initial_capital:,.2f}")
    print(f"{'='*60}\n")

    # 1. Fetch + indicators
    print("[*] Fetching market data...")
    fetcher = DataFetcher()
    df = fetcher.fetch(ticker=args.ticker.upper(), start=args.start, end=args.end)
    engine = IndicatorEngine()
    df_ind = engine.compute_all(df)
    print(f"    [OK] {len(df)} data points with indicators\n")

    # 2. Generate signals
    print("[*] Generating signals across history...")
    import pandas as pd
    signals = []
    for i in range(len(df_ind)):
        row = df_ind.iloc[i]
        if "RSI" in row.index and pd.notna(row["RSI"]):
            if row["RSI"] < 30 and "MACD" in row.index and pd.notna(row["MACD"]):
                if "MACD_Signal" in row.index and pd.notna(row["MACD_Signal"]):
                    if row["MACD"] > row["MACD_Signal"]:
                        signals.append("BUY")
                        continue
            elif row["RSI"] > 70 and "MACD" in row.index and pd.notna(row["MACD"]):
                if "MACD_Signal" in row.index and pd.notna(row["MACD_Signal"]):
                    if row["MACD"] < row["MACD_Signal"]:
                        signals.append("SELL")
                        continue
        signals.append("HOLD")

    signal_series = pd.Series(signals, index=df_ind.index)
    buy_count = (signal_series == "BUY").sum()
    sell_count = (signal_series == "SELL").sum()
    print(f"    [OK] {buy_count} BUY signals, {sell_count} SELL signals\n")

    # 3. Backtest
    print("[*] Running backtest simulation...")
    from config.settings import TradingConfig
    bt_config = TradingConfig(initial_capital=args.initial_capital)
    backtester = Backtester(bt_config)
    result = backtester.run(df_ind, signal_series)

    # 4. Display results
    print(f"\n{'-'*60}")
    print(f"  BACKTEST RESULTS")
    print(f"{'-'*60}")
    print(f"  Initial Capital:    ${result.initial_capital:>12,.2f}")
    print(f"  Final Value:        ${result.final_value:>12,.2f}")
    print(f"  Strategy Return:    {result.total_return:>12.2%}")
    print(f"  Benchmark Return:   {result.benchmark_return:>12.2%}")
    print(f"  Sharpe Ratio:       {result.sharpe_ratio:>12.2f}")
    print(f"  Max Drawdown:       {result.max_drawdown:>12.2%}")
    print(f"  Win Rate:           {result.win_rate:>12.2%}")
    print(f"  Total Trades:       {result.total_trades:>12}")
    print(f"  Winning Trades:     {result.winning_trades:>12}")
    print(f"  Losing Trades:      {result.losing_trades:>12}")
    print(f"{'-'*60}\n")


def cmd_dashboard(args):
    """Launch the web dashboard."""
    print(f"\n{'='*60}")
    print(f"  TrendSense AI -- Web Dashboard")
    print(f"  URL: http://{args.host}:{args.port}")
    print(f"{'='*60}\n")

    from app import app
    app.run(host=args.host, port=args.port, debug=True)


def main():
    parser = argparse.ArgumentParser(
        prog="TrendSense AI",
        description="AI-Powered Trend Trading Platform",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    subparsers = parser.add_subparsers(dest="command", help="Available commands")

    # Analyze
    p_analyze = subparsers.add_parser("analyze", help="Run ML trend analysis")
    p_analyze.add_argument("ticker", help="Ticker symbol (e.g., AAPL, BTC-USD)")
    p_analyze.add_argument("--start", default=DEFAULT_CONFIG.default_start, help="Start date")
    p_analyze.add_argument("--end", default=DEFAULT_CONFIG.default_end, help="End date")

    # Backtest
    p_backtest = subparsers.add_parser("backtest", help="Run strategy backtest")
    p_backtest.add_argument("ticker", help="Ticker symbol")
    p_backtest.add_argument("--start", default=DEFAULT_CONFIG.default_start, help="Start date")
    p_backtest.add_argument("--end", default=DEFAULT_CONFIG.default_end, help="End date")
    p_backtest.add_argument("--initial-capital", type=float, default=DEFAULT_CONFIG.initial_capital)

    # Dashboard
    p_dash = subparsers.add_parser("dashboard", help="Launch web dashboard")
    p_dash.add_argument("--host", default=DEFAULT_CONFIG.host)
    p_dash.add_argument("--port", type=int, default=DEFAULT_CONFIG.port)

    args = parser.parse_args()

    if args.command == "analyze":
        cmd_analyze(args)
    elif args.command == "backtest":
        cmd_backtest(args)
    elif args.command == "dashboard":
        cmd_dashboard(args)
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
