"""
TrendSense AI — Technical Indicator Engine

Pure numpy/pandas computation of 12+ technical indicators
used as features for the ML trend prediction model.
"""
import numpy as np
import pandas as pd

from config.settings import DEFAULT_CONFIG, TradingConfig
from utils.logger import get_logger

log = get_logger(__name__)


class IndicatorEngine:
    """Computes technical indicators on OHLCV DataFrames."""

    def __init__(self, config: TradingConfig = None):
        self.config = config or DEFAULT_CONFIG

    # ── Trend Indicators ──────────────────────────────────

    def sma(self, series: pd.Series, period: int) -> pd.Series:
        """Simple Moving Average."""
        return series.rolling(window=period, min_periods=period).mean()

    def ema(self, series: pd.Series, period: int) -> pd.Series:
        """Exponential Moving Average."""
        return series.ewm(span=period, adjust=False).mean()

    def macd(self, close: pd.Series) -> tuple:
        """MACD line, Signal line, and Histogram."""
        ema_fast = self.ema(close, self.config.ema_short)
        ema_slow = self.ema(close, self.config.ema_long)
        macd_line = ema_fast - ema_slow
        signal_line = self.ema(macd_line, self.config.macd_signal)
        histogram = macd_line - signal_line
        return macd_line, signal_line, histogram

    # ── Momentum Indicators ───────────────────────────────

    def rsi(self, close: pd.Series, period: int = None) -> pd.Series:
        """Relative Strength Index."""
        period = period or self.config.rsi_period
        delta = close.diff()
        gain = delta.where(delta > 0, 0.0)
        loss = -delta.where(delta < 0, 0.0)
        avg_gain = gain.ewm(alpha=1.0 / period, min_periods=period).mean()
        avg_loss = loss.ewm(alpha=1.0 / period, min_periods=period).mean()
        rs = avg_gain / avg_loss.replace(0, np.nan)
        return 100 - (100 / (1 + rs))

    def stochastic(self, high: pd.Series, low: pd.Series, close: pd.Series) -> tuple:
        """Stochastic Oscillator %K and %D."""
        period = self.config.stoch_period
        lowest_low = low.rolling(window=period).min()
        highest_high = high.rolling(window=period).max()
        denom = highest_high - lowest_low
        k = 100 * (close - lowest_low) / denom.replace(0, np.nan)
        d = k.rolling(window=3).mean()
        return k, d

    # ── Volatility Indicators ─────────────────────────────

    def bollinger_bands(self, close: pd.Series) -> tuple:
        """Bollinger Bands (upper, middle, lower)."""
        mid = self.sma(close, self.config.bb_period)
        std = close.rolling(window=self.config.bb_period).std()
        upper = mid + self.config.bb_std * std
        lower = mid - self.config.bb_std * std
        return upper, mid, lower

    def atr(self, high: pd.Series, low: pd.Series, close: pd.Series) -> pd.Series:
        """Average True Range."""
        prev_close = close.shift(1)
        tr1 = high - low
        tr2 = (high - prev_close).abs()
        tr3 = (low - prev_close).abs()
        tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
        return tr.rolling(window=self.config.atr_period).mean()

    # ── Volume Indicators ─────────────────────────────────

    def obv(self, close: pd.Series, volume: pd.Series) -> pd.Series:
        """On-Balance Volume."""
        direction = np.sign(close.diff())
        direction.iloc[0] = 0
        return (volume * direction).cumsum()

    def vwap(self, high: pd.Series, low: pd.Series, close: pd.Series, volume: pd.Series) -> pd.Series:
        """Volume Weighted Average Price (rolling daily approx)."""
        typical_price = (high + low + close) / 3
        cum_tp_vol = (typical_price * volume).cumsum()
        cum_vol = volume.cumsum()
        return cum_tp_vol / cum_vol.replace(0, np.nan)

    # ── Composite Feature Builder ─────────────────────────

    def compute_all(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Compute all technical indicators and add as columns.

        Args:
            df: OHLCV DataFrame with columns: Open, High, Low, Close, Volume.

        Returns:
            DataFrame with original columns plus all indicator columns.
        """
        log.info(f"Computing {14} technical indicators on {len(df)} data points")
        result = df.copy()

        close = result["Close"]
        high = result["High"]
        low = result["Low"]
        volume = result["Volume"]

        # Trend
        result["SMA_20"] = self.sma(close, self.config.sma_short)
        result["SMA_50"] = self.sma(close, self.config.sma_long)
        result["EMA_12"] = self.ema(close, self.config.ema_short)
        result["EMA_26"] = self.ema(close, self.config.ema_long)
        macd_line, signal_line, histogram = self.macd(close)
        result["MACD"] = macd_line
        result["MACD_Signal"] = signal_line
        result["MACD_Hist"] = histogram

        # Momentum
        result["RSI"] = self.rsi(close)
        stoch_k, stoch_d = self.stochastic(high, low, close)
        result["Stoch_K"] = stoch_k
        result["Stoch_D"] = stoch_d

        # Volatility
        bb_upper, bb_mid, bb_lower = self.bollinger_bands(close)
        result["BB_Upper"] = bb_upper
        result["BB_Mid"] = bb_mid
        result["BB_Lower"] = bb_lower
        result["ATR"] = self.atr(high, low, close)

        # Volume
        result["OBV"] = self.obv(close, volume)
        result["VWAP"] = self.vwap(high, low, close, volume)

        # Price-derived features
        result["Returns"] = close.pct_change()
        result["Log_Returns"] = np.log(close / close.shift(1))
        result["Price_SMA20_Ratio"] = close / result["SMA_20"]
        result["Price_SMA50_Ratio"] = close / result["SMA_50"]

        log.info("All indicators computed successfully")
        return result
