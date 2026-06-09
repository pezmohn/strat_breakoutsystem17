from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd

from .config import BacktestConfig, StrategyConfig
from .signals import compute_signals


@dataclass(frozen=True)
class Trade:
    symbol: str
    system: str
    direction: int
    entry_time: pd.Timestamp
    exit_time: pd.Timestamp
    entry: float
    exit: float
    stop: float
    target: float
    shares: int
    pnl: float
    r_multiple: float
    exit_reason: str


@dataclass(frozen=True)
class BacktestResult:
    trades: pd.DataFrame
    signals: pd.DataFrame


def run_backtest(
    data: pd.DataFrame | dict[str, pd.DataFrame],
    strategy_config: StrategyConfig | None = None,
    backtest_config: BacktestConfig | None = None,
) -> BacktestResult:
    strategy_config = strategy_config or StrategyConfig()
    backtest_config = backtest_config or BacktestConfig()

    if isinstance(data, dict):
        all_trades: list[pd.DataFrame] = []
        all_signals: list[pd.DataFrame] = []
        for symbol, frame in data.items():
            frame = frame.copy()
            frame["symbol"] = symbol.upper()
            result = run_backtest(frame, strategy_config, backtest_config)
            all_trades.append(result.trades)
            all_signals.append(result.signals)
        trades = pd.concat(all_trades, ignore_index=True) if all_trades else _empty_trades()
        signals = pd.concat(all_signals).sort_index() if all_signals else pd.DataFrame()
        return BacktestResult(trades=trades, signals=signals)

    frame = data.copy().sort_index()
    signals = compute_signals(frame, strategy_config)
    trades = _simulate(frame, signals, strategy_config, backtest_config)
    return BacktestResult(trades=trades, signals=signals)


def _simulate(frame: pd.DataFrame, signals: pd.DataFrame, strategy_config: StrategyConfig, backtest_config: BacktestConfig) -> pd.DataFrame:
    trades: list[Trade] = []
    symbol = str(frame["symbol"].iloc[0]) if "symbol" in frame.columns and not frame.empty else "UNKNOWN"
    open_until: pd.Timestamp | None = None
    trades_by_day: dict[object, int] = {}

    signal_rows = signals[signals["signal"]].copy()
    for ts, signal in signal_rows.iterrows():
        if open_until is not None and ts <= open_until and backtest_config.one_position_at_a_time:
            continue
        session_date = ts.date()
        if trades_by_day.get(session_date, 0) >= backtest_config.max_trades_per_symbol_day:
            continue

        direction = int(signal["direction"])
        raw_entry = float(signal["entry"])
        raw_stop = float(signal["stop"])
        risk_per_share = abs(raw_entry - raw_stop)
        if risk_per_share <= 0:
            continue
        shares = int(np.floor(strategy_config.risk_usd / risk_per_share))
        shares = max(backtest_config.min_shares, min(backtest_config.max_shares, shares))
        if shares <= 0:
            continue

        entry = _apply_slippage(raw_entry, direction, is_entry=True, bps=backtest_config.slippage_bps)
        target = entry + direction * backtest_config.target_r * risk_per_share
        stop = raw_stop
        future = _future_session(frame, ts, backtest_config)
        if future.empty:
            continue
        exit_price, exit_time, exit_reason = _find_exit(future, direction, stop, target, backtest_config)
        exit_price = _apply_slippage(exit_price, direction, is_entry=False, bps=backtest_config.slippage_bps)
        gross = direction * (exit_price - entry) * shares
        fees = shares * backtest_config.fee_per_share * 2.0
        pnl = gross - fees
        r_multiple = direction * (exit_price - entry) / risk_per_share

        trade = Trade(
            symbol=symbol,
            system=str(signal["system"]),
            direction=direction,
            entry_time=ts,
            exit_time=exit_time,
            entry=entry,
            exit=exit_price,
            stop=stop,
            target=target,
            shares=shares,
            pnl=pnl,
            r_multiple=r_multiple,
            exit_reason=exit_reason,
        )
        trades.append(trade)
        open_until = exit_time
        trades_by_day[session_date] = trades_by_day.get(session_date, 0) + 1

    if not trades:
        return _empty_trades()
    return pd.DataFrame([asdict(trade) for trade in trades])


def _future_session(frame: pd.DataFrame, ts: pd.Timestamp, config: BacktestConfig) -> pd.DataFrame:
    session_date = ts.date()
    minutes = frame.index.hour * 60 + frame.index.minute
    exit_cutoff = 960 - config.exit_minutes_before_close
    mask = (frame.index > ts) & (frame.index.date == session_date) & (minutes < exit_cutoff)
    future = frame.loc[mask]
    if future.empty:
        fallback = frame.loc[(frame.index.date == session_date) & (minutes < 960)]
        return fallback.tail(1)
    return future


def _find_exit(future: pd.DataFrame, direction: int, stop: float, target: float, config: BacktestConfig) -> tuple[float, pd.Timestamp, str]:
    for ts, row in future.iterrows():
        high = float(row["high"])
        low = float(row["low"])
        if direction == 1:
            stopped = low <= stop
            targeted = high >= target
        else:
            stopped = high >= stop
            targeted = low <= target
        if stopped and targeted:
            return stop, ts, "stop_and_target_same_bar_stop_first"
        if stopped:
            return stop, ts, "stop"
        if targeted:
            return target, ts, "target"
    last = future.iloc[-1]
    return float(last["close"]), future.index[-1], "end_of_day"


def _apply_slippage(price: float, direction: int, is_entry: bool, bps: float) -> float:
    slip = bps / 10_000.0
    if direction == 1:
        return price * (1 + slip) if is_entry else price * (1 - slip)
    return price * (1 - slip) if is_entry else price * (1 + slip)


def _empty_trades() -> pd.DataFrame:
    return pd.DataFrame(
        columns=[
            "symbol",
            "system",
            "direction",
            "entry_time",
            "exit_time",
            "entry",
            "exit",
            "stop",
            "target",
            "shares",
            "pnl",
            "r_multiple",
            "exit_reason",
        ]
    )
