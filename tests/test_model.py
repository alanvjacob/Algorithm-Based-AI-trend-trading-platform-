"""Unit tests for the TrendPredictor model."""
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
import pandas as pd
import pytest
from core.indicators import IndicatorEngine
from core.model import TrendPredictor


@pytest.fixture
def indicator_data():
    """Create a synthetic OHLCV DataFrame with indicators."""
    np.random.seed(42)
    n = 200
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


class TestModelTraining:
    def test_train_returns_dict(self, indicator_data):
        model = TrendPredictor()
        result = model.train(indicator_data)
        assert isinstance(result, dict)
        assert "accuracy" in result
        assert "report" in result
        assert "feature_importances" in result

    def test_accuracy_positive(self, indicator_data):
        model = TrendPredictor()
        result = model.train(indicator_data)
        assert 0.0 <= result["accuracy"] <= 1.0

    def test_feature_importances_not_empty(self, indicator_data):
        model = TrendPredictor()
        result = model.train(indicator_data)
        assert len(result["feature_importances"]) > 0


class TestModelPrediction:
    def test_predict_returns_dict(self, indicator_data):
        model = TrendPredictor()
        model.train(indicator_data)
        pred = model.predict(indicator_data)
        assert isinstance(pred, dict)
        assert "prediction" in pred
        assert "confidence" in pred
        assert "probabilities" in pred

    def test_prediction_valid_class(self, indicator_data):
        model = TrendPredictor()
        model.train(indicator_data)
        pred = model.predict(indicator_data)
        assert pred["prediction"] in ["Downtrend", "Sideways", "Uptrend"]

    def test_confidence_range(self, indicator_data):
        model = TrendPredictor()
        model.train(indicator_data)
        pred = model.predict(indicator_data)
        assert 0.0 <= pred["confidence"] <= 1.0

    def test_probabilities_sum_to_one(self, indicator_data):
        model = TrendPredictor()
        model.train(indicator_data)
        pred = model.predict(indicator_data)
        total = sum(pred["probabilities"].values())
        assert abs(total - 1.0) < 1e-6

    def test_predict_without_train_raises(self, indicator_data):
        model = TrendPredictor()
        with pytest.raises(RuntimeError):
            model.predict(indicator_data)
