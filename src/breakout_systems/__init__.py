"""Breakout Systems v1.7 research backtester."""

from .backtest import BacktestResult, Trade, run_backtest
from .config import BacktestConfig, StrategyConfig
from .signals import compute_signals

__all__ = [
    "BacktestConfig",
    "BacktestResult",
    "StrategyConfig",
    "Trade",
    "compute_signals",
    "run_backtest",
]
