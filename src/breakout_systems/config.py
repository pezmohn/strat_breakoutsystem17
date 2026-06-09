from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class StrategyConfig:
    tz: str = "America/New_York"
    atr_len: int = 14
    max_atr_ratio: float = 0.5
    min_stop_pct: float = 0.001
    risk_usd: float = 25.0

    s5_enabled: bool = True
    s5_start_hour: int = 11
    s5_cutoff_hour: int = 15
    s5_warmup_5m_bars: int = 20
    s5_e3_timeout_5m_bars: int = 3

    s5m_enabled: bool = True
    s5m_start_minute: int = 575
    s5m_end_minute: int = 655

    s7_enabled: bool = True

    h8_enabled: bool = True
    h8_min_gap_pct: float = 3.0
    h8_min_price: float = 10.0
    h8_min_ib_range: float = 0.50
    h8_ib_minutes: int = 30
    h8_stop_pct_of_ib: float = 0.15
    h8_min_stop_dollar: float = 0.10
    h8_touch_zone_pct: float = 0.002
    h8_trap_max_bars: int = 5
    h8_entry_cutoff_hour: int = 15
    h8_rvol_threshold: float = 2.0
    h8_rvol_lookback_days: int = 10

    s8_enabled: bool = True
    s8_min_gap_down_pct: float = 3.0
    s8_accept_bars: int = 2
    s8_stop_pct_of_ib: float = 0.02
    s8_entry_cutoff_hour: int = 15
    s8_use_value_area: bool = True
    value_area_pct: float = 70.0
    value_area_bins: int = 50


@dataclass(frozen=True)
class BacktestConfig:
    target_r: float = 2.0
    max_trades_per_symbol_day: int = 3
    one_position_at_a_time: bool = True
    exit_minutes_before_close: int = 5
    slippage_bps: float = 1.0
    fee_per_share: float = 0.005
    min_shares: int = 1
    max_shares: int = 10_000
