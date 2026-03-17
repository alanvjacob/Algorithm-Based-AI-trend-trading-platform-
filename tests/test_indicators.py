"""Unit tests for the IndicatorEngine."""
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
import pandas as pd
import pytest
from core.indicators import IndicatorEngine


@pytest.fixture
def sample_data():
    """Create a synthetic OHLCV DataFrame for testing."""
    np.random.seed(42)
    n = 100
    dates = pd.date_range("2024-01-01", periods=n, freq="D")
    close = 100 + np.cumsum(np.random.randn(n) * 0.5)
    high = close + np.abs(np.random.randn(n) * 0.3)
    low = close - np.abs(np.random.randn(n) * 0.3)
    open_ = close + np.random.randn(n) * 0.1
    volume = np.random.randint(1_000_000, 10_000_000, n).astype(float)

    return pd.DataFrame({
        "Open": open_, "High": high, "Low": low,
        "Close": close, "Volume": volume,
    }, index=dates)


@pytest.fixture
def engine():
    return IndicatorEngine()


class TestSMA:
    def test_sma_length(self, engine, sample_data):
        result = engine.sma(sample_data["Close"], 20)
        assert len(result) == len(sample_data)

    def test_sma_values(self, engine, sample_data):
        result = engine.sma(sample_data["Close"], 20)
        # First 19 values should be NaN
        assert result.iloc[:19].isna().all()
        # 20th value should equal mean of first 20 closes
        expected = sample_data["Close"].iloc[:20].mean()
        assert abs(result.iloc[19] - expected) < 1e-10

    def test_sma_known_values(self, engine):
        series = pd.Series([1, 2, 3, 4, 5, 6, 7, 8, 9, 10], dtype=float)
        result = engine.sma(series, 3)
        assert abs(result.iloc[2] - 2.0) < 1e-10  # (1+2+3)/3
        assert abs(result.iloc[4] - 4.0) < 1e-10  # (3+4+5)/3


class TestEMA:
    def test_ema_length(self, engine, sample_data):
        result = engine.ema(sample_data["Close"], 12)
        assert len(result) == len(sample_data)

    def test_ema_no_nans_after_warmup(self, engine, sample_data):
        result = engine.ema(sample_data["Close"], 12)
        # EMA should have values from the start (ewm doesn't need min_periods by default)
        assert result.notna().sum() == len(sample_data)


class TestRSI:
    def test_rsi_range(self, engine, sample_data):
        result = engine.rsi(sample_data["Close"])
        valid = result.dropna()
        assert (valid >= 0).all() and (valid <= 100).all()

    def test_rsi_length(self, engine, sample_data):
        result = engine.rsi(sample_data["Close"])
        assert len(result) == len(sample_data)


class TestMACD:
    def test_macd_returns_tuple(self, engine, sample_data):
        result = engine.macd(sample_data["Close"])
        assert len(result) == 3

    def test_macd_line_equals_ema_diff(self, engine, sample_data):
        macd_line, _, _ = engine.macd(sample_data["Close"])
        ema12 = engine.ema(sample_data["Close"], 12)
        ema26 = engine.ema(sample_data["Close"], 26)
        expected = ema12 - ema26
        pd.testing.assert_series_equal(macd_line, expected, check_names=False)


class TestComputeAll:
    def test_all_indicators_present(self, engine, sample_data):
        result = engine.compute_all(sample_data)
        expected_cols = [
            "SMA_20", "SMA_50", "EMA_12", "EMA_26",
            "MACD", "MACD_Signal", "MACD_Hist",
            "RSI", "Stoch_K", "Stoch_D",
            "BB_Upper", "BB_Mid", "BB_Lower", "ATR",
            "OBV", "VWAP", "Returns", "Log_Returns",
            "Price_SMA20_Ratio", "Price_SMA50_Ratio",
        ]
        for col in expected_cols:
            assert col in result.columns, f"Missing column: {col}"

    def test_original_columns_preserved(self, engine, sample_data):
        result = engine.compute_all(sample_data)
        for col in ["Open", "High", "Low", "Close", "Volume"]:
            assert col in result.columns
