"""
TrendSense AI — Flask Web Dashboard Server

Serves the interactive dashboard and provides REST API endpoints
for market analysis, backtesting, and indicator data.
"""
import sys
import os

# Ensure project root is on sys.path
sys.path.insert(0, os.path.dirname(__file__))

from flask import Flask, render_template, jsonify, request, send_from_directory
from flask_cors import CORS
import pandas as pd

from config.settings import DEFAULT_CONFIG
from data.fetcher import DataFetcher
from core.indicators import IndicatorEngine
from core.model import TrendPredictor
from core.signals import SignalGenerator
from core.backtester import Backtester
from utils.logger import get_logger

log = get_logger(__name__)

app = Flask(__name__, static_folder="static", template_folder="static")
CORS(app)


# ── Serve Dashboard ───────────────────────────────────────

@app.route("/")
def index():
    return send_from_directory("static", "index.html")


# ── API: Full Analysis Pipeline ───────────────────────────

@app.route("/api/analyze/<ticker>")
def analyze(ticker: str):
    """Run ML analysis pipeline and return signal + metrics."""
    try:
        start = request.args.get("start", DEFAULT_CONFIG.default_start)
        end = request.args.get("end", DEFAULT_CONFIG.default_end)

        log.info(f"Analyzing {ticker} ({start} → {end})")

        # 1. Fetch data
        fetcher = DataFetcher()
        df = fetcher.fetch(ticker=ticker.upper(), start=start, end=end)

        # 2. Compute indicators
        engine = IndicatorEngine()
        df_ind = engine.compute_all(df)

        # 3. Train model & predict
        model = TrendPredictor()
        train_result = model.train(df_ind)
        prediction = model.predict(df_ind)

        # 4. Generate signal
        sig_gen = SignalGenerator()
        signal = sig_gen.generate(ticker.upper(), df_ind, prediction)

        # 5. Prepare chart data (last 120 days for performance)
        chart_df = df_ind.tail(120).copy()
        chart_data = {
            "dates": [str(d.date()) if hasattr(d, "date") else str(d) for d in chart_df.index],
            "open": chart_df["Open"].round(2).tolist(),
            "high": chart_df["High"].round(2).tolist(),
            "low": chart_df["Low"].round(2).tolist(),
            "close": chart_df["Close"].round(2).tolist(),
            "volume": chart_df["Volume"].tolist(),
            "sma_20": chart_df["SMA_20"].round(2).tolist() if "SMA_20" in chart_df else [],
            "sma_50": chart_df["SMA_50"].round(2).tolist() if "SMA_50" in chart_df else [],
            "rsi": chart_df["RSI"].round(2).tolist() if "RSI" in chart_df else [],
            "macd": chart_df["MACD"].round(4).tolist() if "MACD" in chart_df else [],
            "macd_signal": chart_df["MACD_Signal"].round(4).tolist() if "MACD_Signal" in chart_df else [],
            "bb_upper": chart_df["BB_Upper"].round(2).tolist() if "BB_Upper" in chart_df else [],
            "bb_lower": chart_df["BB_Lower"].round(2).tolist() if "BB_Lower" in chart_df else [],
        }

        return jsonify({
            "success": True,
            "ticker": ticker.upper(),
            "signal": signal.to_dict(),
            "model": {
                "accuracy": round(train_result["accuracy"], 4),
                "feature_importances": dict(list(train_result["feature_importances"].items())[:10]),
            },
            "prediction": prediction,
            "chart_data": chart_data,
        })

    except Exception as e:
        log.error(f"Analysis failed for {ticker}: {e}")
        return jsonify({"success": False, "error": str(e)}), 400


# ── API: Backtest ─────────────────────────────────────────

@app.route("/api/backtest/<ticker>")
def backtest(ticker: str):
    """Run backtest and return performance metrics."""
    try:
        start = request.args.get("start", DEFAULT_CONFIG.default_start)
        end = request.args.get("end", DEFAULT_CONFIG.default_end)
        capital = float(request.args.get("capital", DEFAULT_CONFIG.initial_capital))

        log.info(f"Backtesting {ticker} ({start} → {end}), capital=${capital:,.2f}")

        # 1. Fetch + indicators
        fetcher = DataFetcher()
        df = fetcher.fetch(ticker=ticker.upper(), start=start, end=end)
        engine = IndicatorEngine()
        df_ind = engine.compute_all(df)

        # 2. Train model
        model = TrendPredictor()
        model.train(df_ind)

        # 3. Generate signals for all rows
        sig_gen = SignalGenerator()
        signals = []
        for i in range(len(df_ind)):
            row = df_ind.iloc[i]
            # Simple signal from indicator state (without full model prediction per row for speed)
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

        # 4. Run backtest
        from config.settings import TradingConfig
        bt_config = TradingConfig(initial_capital=capital)
        backtester = Backtester(bt_config)
        result = backtester.run(df_ind, signal_series)

        return jsonify({
            "success": True,
            "ticker": ticker.upper(),
            "backtest": result.to_dict(),
        })

    except Exception as e:
        log.error(f"Backtest failed for {ticker}: {e}")
        return jsonify({"success": False, "error": str(e)}), 400


# ── API: Indicators Only ──────────────────────────────────

@app.route("/api/indicators/<ticker>")
def indicators(ticker: str):
    """Return computed indicator values."""
    try:
        start = request.args.get("start", DEFAULT_CONFIG.default_start)
        end = request.args.get("end", DEFAULT_CONFIG.default_end)

        fetcher = DataFetcher()
        df = fetcher.fetch(ticker=ticker.upper(), start=start, end=end)
        engine = IndicatorEngine()
        df_ind = engine.compute_all(df)

        # Return last row's indicators
        latest = df_ind.iloc[-1]
        indicator_vals = {}
        for col in ["SMA_20", "SMA_50", "EMA_12", "EMA_26", "MACD", "MACD_Signal",
                     "RSI", "Stoch_K", "Stoch_D", "BB_Upper", "BB_Mid", "BB_Lower",
                     "ATR", "OBV", "VWAP", "Returns"]:
            if col in latest.index and pd.notna(latest[col]):
                indicator_vals[col] = round(float(latest[col]), 4)

        return jsonify({
            "success": True,
            "ticker": ticker.upper(),
            "indicators": indicator_vals,
            "date": str(df_ind.index[-1].date()) if hasattr(df_ind.index[-1], "date") else str(df_ind.index[-1]),
        })

    except Exception as e:
        log.error(f"Indicators failed for {ticker}: {e}")
        return jsonify({"success": False, "error": str(e)}), 400


if __name__ == "__main__":
    app.run(
        host=DEFAULT_CONFIG.host,
        port=DEFAULT_CONFIG.port,
        debug=DEFAULT_CONFIG.debug,
    )
