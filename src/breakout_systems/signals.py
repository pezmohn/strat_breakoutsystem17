from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .config import StrategyConfig


@dataclass
class PendingE3:
    system: str
    direction: int
    entry: float
    stop: float
    signal_time: pd.Timestamp
    wait_5m: int = 0


def compute_signals(frame: pd.DataFrame, config: StrategyConfig | None = None) -> pd.DataFrame:
    config = config or StrategyConfig()
    symbol = str(frame["symbol"].iloc[0]) if "symbol" in frame.columns and not frame.empty else ""
    data = _prepare(frame, config)
    output = data.copy()
    for col in ["signal", "system", "direction", "entry", "stop", "reason", "risk_per_share", "shares"]:
        output[col] = np.nan
    output["signal"] = False
    output["system"] = ""
    output["direction"] = 0
    output["reason"] = ""

    daily_context = _daily_context(data, config)
    five_min = _five_minute_bars(data)
    five_lookup = _five_minute_state(five_min, daily_context, config)

    for session_date, day in data.groupby("session_date", sort=True):
        if day.empty:
            continue
        day_context = daily_context.get(session_date, {})
        _apply_five_min_systems(output, day, five_lookup, day_context, config)
        _apply_h8_s8_systems(output, day, day_context, config)

    output["risk_per_share"] = (output["entry"] - output["stop"]).abs()
    output["shares"] = np.floor(config.risk_usd / output["risk_per_share"]).replace([np.inf, -np.inf], np.nan)
    output.loc[~output["signal"], ["entry", "stop", "risk_per_share", "shares"]] = np.nan
    if symbol:
        output["symbol"] = symbol
    return output


def _prepare(frame: pd.DataFrame, config: StrategyConfig) -> pd.DataFrame:
    data = frame.copy().sort_index()
    if data.index.tz is None:
        data.index = data.index.tz_localize(config.tz)
    else:
        data.index = data.index.tz_convert(config.tz)
    minutes = data.index.hour * 60 + data.index.minute
    data["minute"] = minutes
    data["session_date"] = data.index.date
    data["is_rth"] = (minutes >= 570) & (minutes < 960)
    data["is_premarket"] = (minutes >= 240) & (minutes < 570)
    return data


def _daily_context(data: pd.DataFrame, config: StrategyConfig) -> dict:
    context: dict = {}
    rth = data[data["is_rth"]]
    grouped = list(rth.groupby("session_date", sort=True))
    prev_close = np.nan
    ranges: list[float] = []
    prev_va: dict | None = None

    for session_date, day in grouped:
        open_bar = day.iloc[0]
        day_range = float(day["high"].max() - day["low"].min())
        atr = float(np.mean(ranges[-config.atr_len:])) if ranges else np.nan
        gap_pct = ((float(open_bar["open"]) - prev_close) / prev_close * 100.0) if prev_close and prev_close > 0 else np.nan
        context[session_date] = {
            "rth_open": float(open_bar["open"]),
            "prev_close": prev_close,
            "gap_pct": gap_pct,
            "atr": atr,
            "adr": float(np.mean(ranges[-14:])) if ranges else np.nan,
            "prev_value_area": prev_va,
        }
        prev_close = float(day["close"].iloc[-1])
        ranges.append(day_range)
        prev_va = _value_area(day, config)
    return context


def _value_area(day: pd.DataFrame, config: StrategyConfig) -> dict | None:
    if day.empty or day["volume"].sum() <= 0:
        return None
    low = float(day["low"].min())
    high = float(day["high"].max())
    if high <= low:
        return None
    bins = np.linspace(low, high, config.value_area_bins + 1)
    typical = ((day["high"] + day["low"] + day["close"]) / 3.0).to_numpy()
    volume = day["volume"].to_numpy()
    bucket = np.clip(np.digitize(typical, bins) - 1, 0, config.value_area_bins - 1)
    profile = np.zeros(config.value_area_bins)
    for idx, vol in zip(bucket, volume):
        profile[idx] += vol
    poc = int(profile.argmax())
    target = profile.sum() * config.value_area_pct / 100.0
    captured = profile[poc]
    lo = hi = poc
    while captured < target and (lo > 0 or hi < config.value_area_bins - 1):
        left = profile[lo - 1] if lo > 0 else -1
        right = profile[hi + 1] if hi < config.value_area_bins - 1 else -1
        if right >= left and hi < config.value_area_bins - 1:
            hi += 1
            captured += profile[hi]
        elif lo > 0:
            lo -= 1
            captured += profile[lo]
        else:
            break
    return {"poc": float((bins[poc] + bins[poc + 1]) / 2.0), "vah": float(bins[hi + 1]), "val": float(bins[lo])}


def _five_minute_bars(data: pd.DataFrame) -> pd.DataFrame:
    rth = data[data["is_rth"]]
    agg = rth.resample("5min", label="right", closed="right", origin="start_day").agg(
        open=("open", "first"),
        high=("high", "max"),
        low=("low", "min"),
        close=("close", "last"),
        volume=("volume", "sum"),
        session_date=("session_date", "last"),
        minute=("minute", "last"),
    )
    return agg.dropna(subset=["open", "high", "low", "close"])


def _five_minute_state(five: pd.DataFrame, daily_context: dict, config: StrategyConfig) -> dict[pd.Timestamp, dict]:
    state: dict[pd.Timestamp, dict] = {}
    for session_date, day in five.groupby("session_date", sort=True):
        atr = daily_context.get(session_date, {}).get("atr", np.nan)
        for pos in range(len(day)):
            row = day.iloc[pos]
            prev = day.iloc[pos - 1] if pos >= 1 else None
            prev2 = day.iloc[pos - 2] if pos >= 2 else None
            info = {
                "bar_count": pos + 1,
                "valid_box": False,
                "valid_stop": False,
                "outside_bar": False,
                "s5_long_setup": False,
                "s5_short_setup": False,
                "s5m_long_setup": False,
                "s5m_short_setup": False,
                "s7_long": False,
                "s7_short": False,
            }
            if prev is not None:
                box_high = max(float(row["high"]), float(prev["high"]))
                box_low = min(float(row["low"]), float(prev["low"]))
                box_range = box_high - box_low
                midpoint = (box_high + box_low) / 2.0
                stop_dist = box_range / 2.0
                atr_ratio = box_range / atr if atr and atr > 0 else np.nan
                outside = float(row["high"]) > float(prev["high"]) and float(row["low"]) < float(prev["low"])
                valid_box = bool(not np.isnan(atr_ratio) and atr_ratio < config.max_atr_ratio)
                valid_stop = bool(stop_dist >= midpoint * config.min_stop_pct)
                broke_high = float(row["high"]) > float(prev["high"])
                broke_low = float(row["low"]) < float(prev["low"])
                minute = int(row["minute"])
                gap = daily_context.get(session_date, {}).get("gap_pct", np.nan)
                s5_window = config.s5_start_hour * 60 <= minute < config.s5_cutoff_hour * 60
                s5m_window = config.s5m_start_minute <= minute < config.s5m_end_minute
                core = valid_box and valid_stop and not outside
                info.update(
                    {
                        "box_high": box_high,
                        "box_low": box_low,
                        "midpoint": midpoint,
                        "atr_ratio": atr_ratio,
                        "valid_box": valid_box,
                        "valid_stop": valid_stop,
                        "outside_bar": outside,
                        "s5_long_setup": config.s5_enabled and core and s5_window and pos + 1 >= config.s5_warmup_5m_bars and broke_high and not broke_low,
                        "s5_short_setup": config.s5_enabled and core and s5_window and pos + 1 >= config.s5_warmup_5m_bars and broke_low and not broke_high,
                        "s5m_long_setup": config.s5m_enabled and core and s5m_window and gap > 0 and broke_high and not broke_low,
                        "s5m_short_setup": config.s5m_enabled and core and s5m_window and gap < 0 and broke_low and not broke_high,
                    }
                )
            if prev is not None and prev2 is not None and info["valid_box"] and not info["outside_bar"] and config.s7_enabled:
                box_high = info["box_high"]
                box_low = info["box_low"]
                failed_long = float(prev2["high"]) > max(float(row["high"]), float(prev["high"])) and float(prev2["close"]) > box_high and float(prev["close"]) <= box_high
                failed_short = float(prev2["low"]) < min(float(row["low"]), float(prev["low"])) and float(prev2["close"]) < box_low and float(prev["close"]) >= box_low
                info["s7_long"] = failed_short
                info["s7_short"] = failed_long
            state[day.index[pos]] = info
    return state


def _apply_five_min_systems(output: pd.DataFrame, day: pd.DataFrame, five_lookup: dict[pd.Timestamp, dict], day_context: dict, config: StrategyConfig) -> None:
    pending: PendingE3 | None = None
    last_5m: pd.Timestamp | None = None
    day_index = set(day.index)
    for ts, row in day.iterrows():
        five_ts = ts.ceil("5min")
        info = five_lookup.get(five_ts)
        if info and five_ts != last_5m:
            last_5m = five_ts
            if pending and five_ts != pending.signal_time:
                pending.wait_5m += 1
                if pending.wait_5m >= config.s5_e3_timeout_5m_bars:
                    pending = None
            if pending is None:
                setup = None
                if info.get("s5_long_setup"):
                    setup = ("S5", 1)
                elif info.get("s5_short_setup"):
                    setup = ("S5", -1)
                elif info.get("s5m_long_setup"):
                    setup = ("S5M", 1)
                elif info.get("s5m_short_setup"):
                    setup = ("S5M", -1)
                if setup:
                    system, direction = setup
                    stop = info["box_low"] if direction == 1 else info["box_high"]
                    pending = PendingE3(system=system, direction=direction, entry=info["midpoint"], stop=stop, signal_time=five_ts)
                if info.get("s7_long"):
                    _mark_signal(output, ts, "S7", 1, float(row["close"]), info["box_low"], "failed_breakout_reversal")
                elif info.get("s7_short"):
                    _mark_signal(output, ts, "S7", -1, float(row["close"]), info["box_high"], "failed_breakout_reversal")
        if pending and ts in day_index:
            filled = float(row["low"]) <= pending.entry if pending.direction == 1 else float(row["high"]) >= pending.entry
            if filled:
                _mark_signal(output, ts, pending.system, pending.direction, pending.entry, pending.stop, "e3_midpoint_fill")
                pending = None


def _apply_h8_s8_systems(output: pd.DataFrame, day: pd.DataFrame, day_context: dict, config: StrategyConfig) -> None:
    rth = day[day["is_rth"]]
    if rth.empty:
        return
    gap = day_context.get("gap_pct", np.nan)
    ib_end = 570 + config.h8_ib_minutes
    ib_window = rth[(rth["minute"] >= 570) & (rth["minute"] < ib_end)]
    if ib_window.empty:
        return
    ib_high = float(ib_window["high"].max())
    ib_low = float(ib_window["low"].min())
    ib_range = ib_high - ib_low
    if ib_range <= 0:
        return
    active = rth[(rth["minute"] >= ib_end) & (rth["minute"] < config.h8_entry_cutoff_hour * 60)]
    h8_ok = (
        config.h8_enabled
        and not np.isnan(gap)
        and abs(gap) >= config.h8_min_gap_pct
        and float(rth["close"].iloc[0]) >= config.h8_min_price
        and ib_range >= config.h8_min_ib_range
    )
    stop_dist = max(ib_range * config.h8_stop_pct_of_ib, config.h8_min_stop_dollar)
    high_touch_count = low_touch_count = 0
    high_trap_bars = low_trap_bars = 0
    high_broken = low_broken = False
    high_retest_used = low_retest_used = False
    s8_consecutive = 0
    s8_triggered = False
    prev_va = day_context.get("prev_value_area")
    s8_val_ok = not config.s8_use_value_area or (prev_va is not None and day_context.get("rth_open", np.nan) < prev_va["val"])

    for ts, row in active.iterrows():
        close = float(row["close"])
        high = float(row["high"])
        low = float(row["low"])
        if h8_ok and not output.at[ts, "signal"]:
            touch_high = high >= ib_high * (1 - config.h8_touch_zone_pct) and high <= ib_high * (1 + config.h8_touch_zone_pct * 2)
            touch_low = low <= ib_low * (1 + config.h8_touch_zone_pct) and low >= ib_low * (1 - config.h8_touch_zone_pct * 2)
            if touch_high and not high_broken:
                high_touch_count += 1
            if touch_low and not low_broken:
                low_touch_count += 1

            if not high_broken and close > ib_high:
                system = "H8_TRAP_LONG" if high_touch_count > 0 and 1 <= high_trap_bars <= config.h8_trap_max_bars else "H8_CLEAN_LONG"
                _mark_signal(output, ts, system, 1, close, close - stop_dist, "ib_breakout")
                high_broken = True
            elif high_touch_count > 0 and not high_broken and close < ib_high:
                high_trap_bars += 1

            if not low_broken and close < ib_low:
                system = "H8_TRAP_SHORT" if low_touch_count > 0 and 1 <= low_trap_bars <= config.h8_trap_max_bars else "H8_CLEAN_SHORT"
                _mark_signal(output, ts, system, -1, close, close + stop_dist, "ib_breakout")
                low_broken = True
            elif low_touch_count > 0 and not low_broken and close > ib_low:
                low_trap_bars += 1

            if high_broken and not high_retest_used and low <= ib_high * (1 + config.h8_touch_zone_pct) and close > ib_high and not output.at[ts, "signal"]:
                _mark_signal(output, ts, "H8_RETEST_LONG", 1, close, close - stop_dist, "ib_retest")
                high_retest_used = True
            if low_broken and not low_retest_used and high >= ib_low * (1 - config.h8_touch_zone_pct) and close < ib_low and not output.at[ts, "signal"]:
                _mark_signal(output, ts, "H8_RETEST_SHORT", -1, close, close + stop_dist, "ib_retest")
                low_retest_used = True

        if (
            config.s8_enabled
            and not s8_triggered
            and not np.isnan(gap)
            and gap <= -config.s8_min_gap_down_pct
            and s8_val_ok
            and int(row["minute"]) < config.s8_entry_cutoff_hour * 60
        ):
            s8_consecutive = s8_consecutive + 1 if close < ib_low else 0
            if s8_consecutive >= config.s8_accept_bars and not output.at[ts, "signal"]:
                stop = ib_low + config.s8_stop_pct_of_ib * ib_range
                _mark_signal(output, ts, "S8", -1, close, stop, "ib_extension_short")
                s8_triggered = True


def _mark_signal(output: pd.DataFrame, ts: pd.Timestamp, system: str, direction: int, entry: float, stop: float, reason: str) -> None:
    if entry <= 0 or stop <= 0 or abs(entry - stop) == 0:
        return
    output.at[ts, "signal"] = True
    output.at[ts, "system"] = system
    output.at[ts, "direction"] = direction
    output.at[ts, "entry"] = float(entry)
    output.at[ts, "stop"] = float(stop)
    output.at[ts, "reason"] = reason
