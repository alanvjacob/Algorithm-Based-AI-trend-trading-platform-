"""
TrendSense AI — Centralized Configuration
"""
from dataclasses import dataclass, field
from typing import List
import os


@dataclass
class TradingConfig:
    """Core trading configuration parameters."""

    # ── Data ──────────────────────────────────────────────
    default_ticker: str = "AAPL"
    default_start: str = "2024-01-01"
    default_end: str = "2026-03-01"
    interval: str = "1d"
    cache_dir: str = os.path.join(os.path.dirname(os.path.dirname(__file__)), "data", "cache")

    # ── Technical Indicators ──────────────────────────────
    sma_short: int = 20
    sma_long: int = 50
    ema_short: int = 12
    ema_long: int = 26
    macd_signal: int = 9
    rsi_period: int = 14
    bb_period: int = 20
    bb_std: float = 2.0
    atr_period: int = 14
    stoch_period: int = 14

    # ── Model ─────────────────────────────────────────────
    n_estimators: int = 200
    max_depth: int = 10
    test_size: float = 0.2
    random_state: int = 42
    lookback_periods: int = 5
    prediction_classes: List[str] = field(
        default_factory=lambda: ["Downtrend", "Sideways", "Uptrend"]
    )

    # ── Risk Management ───────────────────────────────────
    risk_per_trade: float = 0.02       # 2% of portfolio per trade
    max_drawdown_pct: float = 0.15     # 15% max drawdown kill-switch
    max_position_pct: float = 0.25     # 25% max single position
    stop_loss_atr_mult: float = 2.0    # Stop-loss at 2x ATR

    # ── Backtesting ───────────────────────────────────────
    initial_capital: float = 10000.0
    commission_pct: float = 0.001      # 0.1% commission

    # ── Signal ────────────────────────────────────────────
    min_confidence: float = 0.55       # Minimum confidence to generate signal
    min_confirmations: int = 2         # Minimum indicator confirmations

    # ── Server ────────────────────────────────────────────
    host: str = "127.0.0.1"
    port: int = 5000
    debug: bool = True


# Global default config instance
DEFAULT_CONFIG = TradingConfig()
