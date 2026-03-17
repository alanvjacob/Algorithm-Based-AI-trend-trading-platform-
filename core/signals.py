"""
TrendSense AI — Signal Generator

Produces BUY/SELL/HOLD signals by combining ML predictions
with multi-factor indicator confirmations.
"""
from dataclasses import dataclass, field
from datetime import datetime
from typing import List
import pandas as pd

from config.settings import DEFAULT_CONFIG, TradingConfig
from utils.logger import get_logger

log = get_logger(__name__)


@dataclass
class SignalReport:
    """Structured trade signal output."""
    ticker: str
    signal: str                          # BUY, SELL, or HOLD
    confidence: float                    # ML model confidence
    prediction: str                      # Uptrend, Downtrend, Sideways
    timestamp: str = ""
    supporting_indicators: List[str] = field(default_factory=list)
    indicator_summary: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {
            "ticker": self.ticker,
            "signal": self.signal,
            "confidence": round(self.confidence, 4),
            "prediction": self.prediction,
            "timestamp": self.timestamp,
            "supporting_indicators": self.supporting_indicators,
            "indicator_summary": self.indicator_summary,
        }


class SignalGenerator:
    """
    Multi-factor signal engine.

    A signal only fires when the ML prediction aligns with at least
    `min_confirmations` indicator confirmations.
    """

    def __init__(self, config: TradingConfig = None):
        self.config = config or DEFAULT_CONFIG

    def _check_confirmations(self, row: pd.Series) -> tuple:
        """
        Check how many indicators confirm a BUY or SELL bias.

        Returns:
            (buy_confirmations: list, sell_confirmations: list)
        """
        buy_signals = []
        sell_signals = []

        # ── RSI ───────────────────────────────────────────
        if "RSI" in row.index and pd.notna(row["RSI"]):
            rsi = row["RSI"]
            if rsi < 30:
                buy_signals.append(f"RSI oversold ({rsi:.1f})")
            elif rsi > 70:
                sell_signals.append(f"RSI overbought ({rsi:.1f})")

        # ── MACD Crossover ────────────────────────────────
        if "MACD" in row.index and "MACD_Signal" in row.index:
            if pd.notna(row["MACD"]) and pd.notna(row["MACD_Signal"]):
                if row["MACD"] > row["MACD_Signal"]:
                    buy_signals.append("MACD bullish crossover")
                elif row["MACD"] < row["MACD_Signal"]:
                    sell_signals.append("MACD bearish crossover")

        # ── Price vs SMA ──────────────────────────────────
        if "Close" in row.index and "SMA_20" in row.index:
            if pd.notna(row["SMA_20"]):
                if row["Close"] > row["SMA_20"]:
                    buy_signals.append("Price above SMA-20")
                else:
                    sell_signals.append("Price below SMA-20")

        if "Close" in row.index and "SMA_50" in row.index:
            if pd.notna(row["SMA_50"]):
                if row["Close"] > row["SMA_50"]:
                    buy_signals.append("Price above SMA-50")
                else:
                    sell_signals.append("Price below SMA-50")

        # ── Bollinger Bands ───────────────────────────────
        if "Close" in row.index and "BB_Lower" in row.index and "BB_Upper" in row.index:
            if pd.notna(row["BB_Lower"]) and pd.notna(row["BB_Upper"]):
                if row["Close"] <= row["BB_Lower"]:
                    buy_signals.append("Price at lower Bollinger Band")
                elif row["Close"] >= row["BB_Upper"]:
                    sell_signals.append("Price at upper Bollinger Band")

        # ── Stochastic ────────────────────────────────────
        if "Stoch_K" in row.index and "Stoch_D" in row.index:
            if pd.notna(row["Stoch_K"]) and pd.notna(row["Stoch_D"]):
                if row["Stoch_K"] < 20 and row["Stoch_K"] > row["Stoch_D"]:
                    buy_signals.append("Stochastic bullish crossover in oversold")
                elif row["Stoch_K"] > 80 and row["Stoch_K"] < row["Stoch_D"]:
                    sell_signals.append("Stochastic bearish crossover in overbought")

        return buy_signals, sell_signals

    def generate(self, ticker: str, df: pd.DataFrame, prediction: dict) -> SignalReport:
        """
        Generate a trade signal for the latest data point.

        Args:
            ticker: Asset ticker symbol.
            df: DataFrame with OHLCV + indicator columns.
            prediction: Dict from TrendPredictor.predict() with
                       'prediction', 'confidence', 'probabilities'.

        Returns:
            SignalReport with signal, confidence, and supporting indicators.
        """
        latest = df.iloc[-1]
        pred = prediction["prediction"]
        conf = prediction["confidence"]

        buy_confirms, sell_confirms = self._check_confirmations(latest)

        # Build indicator summary
        indicator_summary = {}
        for col in ["RSI", "MACD", "MACD_Signal", "Stoch_K", "ATR", "SMA_20", "SMA_50"]:
            if col in latest.index and pd.notna(latest[col]):
                indicator_summary[col] = round(float(latest[col]), 4)

        # ── Decision Logic ────────────────────────────────
        signal = "HOLD"
        supporting = []

        if pred == "Uptrend" and conf >= self.config.min_confidence:
            if len(buy_confirms) >= self.config.min_confirmations:
                signal = "BUY"
                supporting = buy_confirms
            else:
                supporting = buy_confirms
                signal = "HOLD"  # Not enough confirmations

        elif pred == "Downtrend" and conf >= self.config.min_confidence:
            if len(sell_confirms) >= self.config.min_confirmations:
                signal = "SELL"
                supporting = sell_confirms
            else:
                supporting = sell_confirms
                signal = "HOLD"

        else:
            # Sideways or low confidence
            supporting = buy_confirms + sell_confirms

        timestamp = str(latest.name) if hasattr(latest, "name") else str(datetime.now())

        report = SignalReport(
            ticker=ticker,
            signal=signal,
            confidence=conf,
            prediction=pred,
            timestamp=timestamp,
            supporting_indicators=supporting,
            indicator_summary=indicator_summary,
        )

        log.info(f"Signal: {signal} | Prediction: {pred} | Confidence: {conf:.2%}")
        return report
