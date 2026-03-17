"""Unit tests for the Backtester."""
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
import pandas as pd
import pytest
from core.backtester import Backtester, BacktestResult
from core.indicators import IndicatorEngine
from config.settings import TradingConfig


@pytest.fixture
def backtest_data():
    """Create synthetic data with indicators for backtesting."""
    np.random.seed(42)
    n = 100
    dates = pd.date_range("2024-01-01", periods=n, freq="D")
    close = 100 + np.cumsum(np.random.randn(n) * 0.5)
    high = close + np.abs(np.random.randn(n) * 0.3)
    low = close - np.abs(np.random.randn(n) * 0.3)
    open_ = close + np.random.randn(n) * 0.1
    volume = np.random.randint(1_000_000, 10_000_000, n).astype(float)

    df = pd.DataFrame({
        "Open": open_, "High": high, "Low": low,
        "Close": close, "Volume": volume,
    }, index=dates)

    engine = IndicatorEngine()
    return engine.compute_all(df)


class TestBacktester:
    def test_all_hold_returns_capital(self, backtest_data):
        """If we only HOLD, portfolio should equal initial capital."""
        config = TradingConfig(initial_capital=10000)
        bt = Backtester(config)
        signals = pd.Series(["HOLD"] * len(backtest_data), index=backtest_data.index)
        result = bt.run(backtest_data, signals)

        assert isinstance(result, BacktestResult)
        assert result.final_value == pytest.approx(10000, abs=1)
        assert result.total_trades == 0

    def test_result_has_equity_curve(self, backtest_data):
        config = TradingConfig(initial_capital=10000)
        bt = Backtester(config)
        signals = pd.Series(["HOLD"] * len(backtest_data), index=backtest_data.index)
        result = bt.run(backtest_data, signals)

        assert len(result.equity_curve) == len(backtest_data)
        assert len(result.equity_dates) == len(backtest_data)

    def test_benchmark_return_matches(self, backtest_data):
        config = TradingConfig(initial_capital=10000)
        bt = Backtester(config)
        signals = pd.Series(["HOLD"] * len(backtest_data), index=backtest_data.index)
        result = bt.run(backtest_data, signals)

        expected_benchmark = (float(backtest_data.iloc[-1]["Close"]) /
                              float(backtest_data.iloc[0]["Close"])) - 1
        assert result.benchmark_return == pytest.approx(expected_benchmark, abs=1e-4)

    def test_buy_sell_generates_trades(self, backtest_data):
        config = TradingConfig(initial_capital=10000)
        bt = Backtester(config)

        # Create alternating buy/sell signals
        signals = []
        for i in range(len(backtest_data)):
            if i == 50:
                signals.append("BUY")
            elif i == 80:
                signals.append("SELL")
            else:
                signals.append("HOLD")

        signal_series = pd.Series(signals, index=backtest_data.index)
        result = bt.run(backtest_data, signal_series)

        assert result.total_trades >= 1

    def test_to_dict_format(self, backtest_data):
        config = TradingConfig(initial_capital=10000)
        bt = Backtester(config)
        signals = pd.Series(["HOLD"] * len(backtest_data), index=backtest_data.index)
        result = bt.run(backtest_data, signals)

        d = result.to_dict()
        assert isinstance(d, dict)
        assert "initial_capital" in d
        assert "final_value" in d
        assert "sharpe_ratio" in d
        assert "max_drawdown" in d
