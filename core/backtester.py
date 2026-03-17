"""
TrendSense AI — Backtesting Engine

Simulates trades over historical data, tracks portfolio value,
and calculates performance metrics against a buy-and-hold benchmark.
"""
from dataclasses import dataclass, field
from typing import List
import numpy as np
import pandas as pd

from config.settings import DEFAULT_CONFIG, TradingConfig
from core.risk_manager import RiskManager
from utils.logger import get_logger

log = get_logger(__name__)


@dataclass
class Trade:
    """Record of a single trade."""
    date: str
    action: str           # BUY or SELL
    price: float
    shares: int
    value: float
    portfolio_value: float


@dataclass
class BacktestResult:
    """Complete backtest output."""
    initial_capital: float
    final_value: float
    total_return: float
    benchmark_return: float
    sharpe_ratio: float
    max_drawdown: float
    win_rate: float
    total_trades: int
    winning_trades: int
    losing_trades: int
    equity_curve: List[float] = field(default_factory=list)
    equity_dates: List[str] = field(default_factory=list)
    benchmark_curve: List[float] = field(default_factory=list)
    trade_log: List[dict] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "initial_capital": self.initial_capital,
            "final_value": round(self.final_value, 2),
            "total_return": round(self.total_return, 4),
            "benchmark_return": round(self.benchmark_return, 4),
            "sharpe_ratio": round(self.sharpe_ratio, 4),
            "max_drawdown": round(self.max_drawdown, 4),
            "win_rate": round(self.win_rate, 4),
            "total_trades": self.total_trades,
            "winning_trades": self.winning_trades,
            "losing_trades": self.losing_trades,
            "equity_curve": [round(v, 2) for v in self.equity_curve],
            "equity_dates": self.equity_dates,
            "benchmark_curve": [round(v, 2) for v in self.benchmark_curve],
            "trade_log": self.trade_log,
        }


class Backtester:
    """
    Historical strategy backtesting engine.

    Simulates trading using generated signals, tracking portfolio value
    and computing standard performance metrics.
    """

    def __init__(self, config: TradingConfig = None):
        self.config = config or DEFAULT_CONFIG
        self.risk_mgr = RiskManager(config)

    def run(self, df: pd.DataFrame, signals: pd.Series) -> BacktestResult:
        """
        Run a backtest over historical data with given signals.

        Args:
            df: OHLCV + indicator DataFrame.
            signals: pd.Series of signal strings ('BUY', 'SELL', 'HOLD')
                     aligned with df index.

        Returns:
            BacktestResult with all performance metrics.
        """
        capital = self.config.initial_capital
        cash = capital
        shares = 0
        position_entry = 0.0
        commission = self.config.commission_pct

        equity_curve = []
        equity_dates = []
        trade_log = []
        trade_returns = []

        self.risk_mgr.reset()

        log.info(f"Starting backtest: ${capital:,.2f} capital, {len(df)} data points")

        for i in range(len(df)):
            row = df.iloc[i]
            close = float(row["Close"])
            atr = float(row["ATR"]) if "ATR" in row.index and pd.notna(row["ATR"]) else 0.0
            date_str = str(df.index[i].date()) if hasattr(df.index[i], "date") else str(df.index[i])

            portfolio_value = cash + shares * close

            # Check drawdown kill-switch
            if self.risk_mgr.check_drawdown(portfolio_value):
                # Liquidate if halted
                if shares > 0:
                    sell_value = shares * close * (1 - commission)
                    cash += sell_value
                    trade_log.append(Trade(
                        date=date_str, action="SELL (HALT)", price=close,
                        shares=shares, value=sell_value, portfolio_value=cash
                    ))
                    pnl = close - position_entry
                    trade_returns.append(pnl / position_entry if position_entry > 0 else 0)
                    shares = 0

                equity_curve.append(cash)
                equity_dates.append(date_str)
                continue

            signal = signals.iloc[i] if i < len(signals) else "HOLD"

            # ── BUY Logic ─────────────────────────────────
            if signal == "BUY" and shares == 0 and atr > 0:
                size = self.risk_mgr.position_size(portfolio_value, close, atr)
                cost = size * close * (1 + commission)

                if size > 0 and cost <= cash:
                    cash -= cost
                    shares = size
                    position_entry = close
                    trade_log.append(Trade(
                        date=date_str, action="BUY", price=close,
                        shares=size, value=cost, portfolio_value=cash + shares * close
                    ))

            # ── SELL Logic ────────────────────────────────
            elif signal == "SELL" and shares > 0:
                sell_value = shares * close * (1 - commission)
                cash += sell_value

                pnl = close - position_entry
                trade_returns.append(pnl / position_entry if position_entry > 0 else 0)

                trade_log.append(Trade(
                    date=date_str, action="SELL", price=close,
                    shares=shares, value=sell_value, portfolio_value=cash
                ))
                shares = 0

            # ── Stop-loss check ───────────────────────────
            elif shares > 0 and atr > 0:
                sl = self.risk_mgr.stop_loss_price(position_entry, atr, "long")
                if close <= sl:
                    sell_value = shares * close * (1 - commission)
                    cash += sell_value
                    pnl = close - position_entry
                    trade_returns.append(pnl / position_entry if position_entry > 0 else 0)

                    trade_log.append(Trade(
                        date=date_str, action="SELL (STOP)", price=close,
                        shares=shares, value=sell_value, portfolio_value=cash
                    ))
                    shares = 0

            portfolio_value = cash + shares * close
            equity_curve.append(portfolio_value)
            equity_dates.append(date_str)

        # ── Final liquidation ─────────────────────────────
        final_value = cash + shares * float(df.iloc[-1]["Close"])
        if shares > 0:
            pnl = float(df.iloc[-1]["Close"]) - position_entry
            trade_returns.append(pnl / position_entry if position_entry > 0 else 0)

        # ── Benchmark (buy-and-hold) ──────────────────────
        benchmark_start = float(df.iloc[0]["Close"])
        benchmark_curve = [capital * (float(df.iloc[i]["Close"]) / benchmark_start) for i in range(len(df))]
        benchmark_return = (float(df.iloc[-1]["Close"]) / benchmark_start) - 1

        # ── Metrics ───────────────────────────────────────
        total_return = (final_value / capital) - 1

        # Sharpe Ratio (annualized, assuming daily)
        if len(equity_curve) > 1:
            daily_returns = pd.Series(equity_curve).pct_change().dropna()
            sharpe = (daily_returns.mean() / daily_returns.std() * np.sqrt(252)
                      if daily_returns.std() > 0 else 0.0)
        else:
            sharpe = 0.0

        # Max Drawdown
        peak = pd.Series(equity_curve).cummax()
        drawdowns = (pd.Series(equity_curve) - peak) / peak
        max_dd = abs(float(drawdowns.min())) if len(drawdowns) > 0 else 0.0

        # Win Rate
        winning = [r for r in trade_returns if r > 0]
        losing = [r for r in trade_returns if r <= 0]
        win_rate = len(winning) / len(trade_returns) if trade_returns else 0.0

        result = BacktestResult(
            initial_capital=capital,
            final_value=final_value,
            total_return=total_return,
            benchmark_return=benchmark_return,
            sharpe_ratio=float(sharpe),
            max_drawdown=max_dd,
            win_rate=win_rate,
            total_trades=len(trade_returns),
            winning_trades=len(winning),
            losing_trades=len(losing),
            equity_curve=equity_curve,
            equity_dates=equity_dates,
            benchmark_curve=benchmark_curve,
            trade_log=[{
                "date": t.date, "action": t.action, "price": t.price,
                "shares": t.shares, "value": round(t.value, 2),
                "portfolio_value": round(t.portfolio_value, 2)
            } for t in trade_log],
        )

        log.info(
            f"Backtest complete: Return={total_return:.2%} | "
            f"Sharpe={sharpe:.2f} | MaxDD={max_dd:.2%} | "
            f"WinRate={win_rate:.2%} ({len(trade_returns)} trades)"
        )

        return result
