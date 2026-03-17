"""
TrendSense AI — ML Trend Prediction Model

Random Forest classifier that predicts market direction
(Uptrend / Downtrend / Sideways) from technical indicator features.
"""
import os
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, accuracy_score
import joblib

from config.settings import DEFAULT_CONFIG, TradingConfig
from utils.logger import get_logger

log = get_logger(__name__)

MODELS_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "models")


class TrendPredictor:
    """
    Machine learning model for market trend prediction.

    Uses a Random Forest classifier trained on technical indicators
    to classify the next period's direction as Uptrend, Downtrend, or Sideways.
    """

    # Feature columns used by the model
    FEATURE_COLS = [
        "SMA_20", "SMA_50", "EMA_12", "EMA_26",
        "MACD", "MACD_Signal", "MACD_Hist",
        "RSI", "Stoch_K", "Stoch_D",
        "BB_Upper", "BB_Mid", "BB_Lower", "ATR",
        "OBV", "VWAP",
        "Returns", "Log_Returns",
        "Price_SMA20_Ratio", "Price_SMA50_Ratio",
    ]

    def __init__(self, config: TradingConfig = None):
        self.config = config or DEFAULT_CONFIG
        self.model = None
        self.feature_importances_ = None
        self.accuracy_ = None
        self.report_ = None
        os.makedirs(MODELS_DIR, exist_ok=True)

    # ── Label Generation ──────────────────────────────────

    def _generate_labels(self, df: pd.DataFrame) -> pd.Series:
        """
        Label each row based on FUTURE returns (shift -1 to avoid look-ahead bias).

        Labels:
            0 = Downtrend  (return < -0.5%)
            1 = Sideways    (-0.5% <= return <= 0.5%)
            2 = Uptrend     (return > 0.5%)
        """
        future_return = df["Close"].pct_change().shift(-1)

        labels = pd.Series(1, index=df.index, name="Trend_Label")  # default Sideways
        labels[future_return > 0.005] = 2   # Uptrend
        labels[future_return < -0.005] = 0  # Downtrend

        return labels

    # ── Feature Preparation ───────────────────────────────

    def _prepare_features(self, df: pd.DataFrame) -> tuple:
        """
        Extract feature matrix X and label vector y from indicator DataFrame.
        Adds lagged features for temporal context.
        """
        # Lagged features
        for col in ["Returns", "RSI", "MACD"]:
            if col in df.columns:
                for lag in range(1, self.config.lookback_periods + 1):
                    df[f"{col}_lag{lag}"] = df[col].shift(lag)

        labels = self._generate_labels(df)

        # Build feature list (base + lagged)
        feature_cols = self.FEATURE_COLS.copy()
        for col in ["Returns", "RSI", "MACD"]:
            for lag in range(1, self.config.lookback_periods + 1):
                feature_cols.append(f"{col}_lag{lag}")

        # Filter to available columns
        available = [c for c in feature_cols if c in df.columns]

        # Drop NaN rows
        combined = df[available].copy()
        combined["label"] = labels
        combined.dropna(inplace=True)

        X = combined[available].values
        y = combined["label"].values.astype(int)

        return X, y, available

    # ── Training ──────────────────────────────────────────

    def train(self, df: pd.DataFrame) -> dict:
        """
        Train the Random Forest model on indicator-enriched data.

        Args:
            df: DataFrame with OHLCV + indicator columns.

        Returns:
            dict with accuracy, classification report, and feature importances.
        """
        log.info("Preparing features and labels for training...")
        X, y, feature_names = self._prepare_features(df.copy())

        log.info(f"Dataset: {X.shape[0]} samples, {X.shape[1]} features")
        log.info(f"Class distribution: {dict(zip(*np.unique(y, return_counts=True)))}")

        # Walk-forward style split (keep temporal order)
        split_idx = int(len(X) * (1 - self.config.test_size))
        X_train, X_test = X[:split_idx], X[split_idx:]
        y_train, y_test = y[:split_idx], y[split_idx:]

        log.info(f"Train: {len(X_train)} | Test: {len(X_test)}")

        # Train model
        self.model = RandomForestClassifier(
            n_estimators=self.config.n_estimators,
            max_depth=self.config.max_depth,
            random_state=self.config.random_state,
            n_jobs=-1,
            class_weight="balanced",
        )
        self.model.fit(X_train, y_train)

        # Evaluate
        y_pred = self.model.predict(X_test)
        self.accuracy_ = accuracy_score(y_test, y_pred)
        self.report_ = classification_report(
            y_test, y_pred,
            target_names=self.config.prediction_classes,
            output_dict=True,
        )
        self.feature_importances_ = dict(
            sorted(
                zip(feature_names, self.model.feature_importances_),
                key=lambda x: x[1],
                reverse=True,
            )
        )

        log.info(f"Model accuracy: {self.accuracy_:.2%}")
        log.info(f"Top 5 features: {list(self.feature_importances_.items())[:5]}")

        return {
            "accuracy": self.accuracy_,
            "report": self.report_,
            "feature_importances": self.feature_importances_,
        }

    # ── Prediction ────────────────────────────────────────

    def predict(self, df: pd.DataFrame) -> dict:
        """
        Predict trend for the latest data point.

        Returns:
            dict with 'prediction', 'confidence', and 'probabilities'.
        """
        if self.model is None:
            raise RuntimeError("Model not trained. Call train() first.")

        X, _, feature_names = self._prepare_features(df.copy())

        if len(X) == 0:
            raise ValueError("No valid feature rows after NaN drop.")

        latest = X[-1].reshape(1, -1)
        pred_class = self.model.predict(latest)[0]
        probas = self.model.predict_proba(latest)[0]

        prediction = self.config.prediction_classes[pred_class]
        confidence = float(probas[pred_class])

        prob_dict = {
            cls: float(p) for cls, p in zip(self.config.prediction_classes, probas)
        }

        log.info(f"Prediction: {prediction} (confidence: {confidence:.2%})")

        return {
            "prediction": prediction,
            "confidence": confidence,
            "probabilities": prob_dict,
        }

    # ── Persistence ───────────────────────────────────────

    def save(self, ticker: str):
        """Save trained model to disk."""
        path = os.path.join(MODELS_DIR, f"{ticker}_model.joblib")
        joblib.dump(self.model, path)
        log.info(f"Model saved → {path}")

    def load(self, ticker: str) -> bool:
        """Load a previously trained model."""
        path = os.path.join(MODELS_DIR, f"{ticker}_model.joblib")
        if os.path.exists(path):
            self.model = joblib.load(path)
            log.info(f"Model loaded ← {path}")
            return True
        log.warning(f"No saved model for {ticker}")
        return False
