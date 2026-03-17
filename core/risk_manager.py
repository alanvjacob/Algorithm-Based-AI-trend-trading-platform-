"""
TrendSense AI — Risk Management Module

Position sizing, stop-loss calculation, drawdown monitoring,
and exposure limit enforcement.
"""
import pandas as pd

from config.settings import DEFAULT_CONFIG, TradingConfig
from utils.logger import get_logger

log = get_logger(__name__)


class RiskManager:
    """Portfolio risk management and position sizing engine."""

    def __init__(self, config: TradingConfig = None):
        self.config = config or DEFAULT_CONFIG
        self._peak_value = 0.0
        self._halted = False

    def position_size(self, portfolio_value: float, entry_price: float, atr: float) -> int:
        """
        Calculate number of shares based on fixed-% risk per trade.

        Risk amount = portfolio_value * risk_per_trade
        Position = risk_amount / (ATR * stop_loss_atr_mult)
        """
        if atr <= 0 or entry_price <= 0:
            return 0

        risk_amount = portfolio_value * self.config.risk_per_trade
        stop_distance = atr * self.config.stop_loss_atr_mult

        shares = int(risk_amount / stop_distance)

        # Enforce max position limit
        max_shares = int((portfolio_value * self.config.max_position_pct) / entry_price)
        shares = min(shares, max_shares)

        return max(shares, 0)

    def stop_loss_price(self, entry_price: float, atr: float, direction: str = "long") -> float:
        """
        Calculate dynamic stop-loss price based on ATR.

        Args:
            entry_price: Trade entry price.
            atr: Current ATR value.
            direction: 'long' or 'short'.

        Returns:
            Stop-loss price.
        """
        distance = atr * self.config.stop_loss_atr_mult
        if direction == "long":
            return entry_price - distance
        else:
            return entry_price + distance

    def check_drawdown(self, portfolio_value: float) -> bool:
        """
        Check if max drawdown threshold has been breached.

        Returns:
            True if trading should be halted.
        """
        self._peak_value = max(self._peak_value, portfolio_value)

        if self._peak_value > 0:
            drawdown = (self._peak_value - portfolio_value) / self._peak_value
            if drawdown >= self.config.max_drawdown_pct:
                if not self._halted:
                    log.warning(
                        f"⚠ MAX DRAWDOWN BREACHED: {drawdown:.2%} >= {self.config.max_drawdown_pct:.2%}. "
                        f"Trading halted."
                    )
                    self._halted = True
                return True

        return False

    def reset(self):
        """Reset the risk manager state."""
        self._peak_value = 0.0
        self._halted = False

    @property
    def is_halted(self) -> bool:
        return self._halted
