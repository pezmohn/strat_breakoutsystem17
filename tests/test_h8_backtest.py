from __future__ import annotations

import unittest

import pandas as pd

from breakout_systems import BacktestConfig, StrategyConfig, compute_signals, run_backtest
from breakout_systems.reporting import build_recommendations, summarize_trades


class H8BacktestTest(unittest.TestCase):
    def test_h8_clean_long_signal_and_target_trade(self) -> None:
        data = _sample_intraday()
        strategy = StrategyConfig(
            risk_usd=100,
            h8_min_gap_pct=2.0,
            h8_min_ib_range=0.5,
            h8_min_price=10.0,
            s5_enabled=False,
            s5m_enabled=False,
            s7_enabled=False,
            s8_enabled=False,
        )
        backtest = BacktestConfig(target_r=1.0, slippage_bps=0.0, fee_per_share=0.0)

        signals = compute_signals(data, strategy)
        h8 = signals[(signals["signal"]) & (signals["system"] == "H8_CLEAN_LONG")]

        self.assertEqual(len(h8), 1)
        self.assertEqual(h8.iloc[0]["direction"], 1)
        self.assertGreater(h8.iloc[0]["entry"], h8.iloc[0]["stop"])

        result = run_backtest(data, strategy, backtest)

        self.assertEqual(len(result.trades), 1)
        trade = result.trades.iloc[0]
        self.assertEqual(trade["system"], "H8_CLEAN_LONG")
        self.assertEqual(trade["exit_reason"], "target")
        self.assertAlmostEqual(trade["r_multiple"], 1.0)

    def test_reporting_builds_recommendation_rows(self) -> None:
        trades = pd.DataFrame(
            {
                "symbol": ["AAA", "AAA", "BBB"],
                "system": ["H8_CLEAN_LONG", "H8_CLEAN_LONG", "S7"],
                "direction": [1, 1, -1],
                "pnl": [50.0, -10.0, 5.0],
                "r_multiple": [1.0, -0.2, 0.1],
            }
        )

        summary = summarize_trades(trades, ["system", "direction"])
        recs = build_recommendations(trades, min_trades=1)

        self.assertEqual(set(summary["system"]), {"H8_CLEAN_LONG", "S7"})
        self.assertIn("stance", recs.columns)
        self.assertFalse(recs.empty)


def _sample_intraday() -> pd.DataFrame:
    first = _make_day("2026-05-01", open_price=100.0, close_price=100.0, breakout=False)
    second = _make_day("2026-05-04", open_price=104.0, close_price=106.0, breakout=True)
    data = pd.concat([first, second])
    data["symbol"] = "AAPL"
    return data


def _make_day(day: str, open_price: float, close_price: float, breakout: bool) -> pd.DataFrame:
    index = pd.date_range(f"{day} 09:30", f"{day} 15:59", freq="1min", tz="America/New_York")
    rows = []
    price = open_price
    for ts in index:
        minute = ts.hour * 60 + ts.minute
        if breakout and 570 <= minute < 600:
            high = 105.00
            low = 103.50
            close = 104.20
        elif breakout and minute == 600:
            high = 105.70
            low = 105.20
            close = 105.60
        elif breakout and minute == 601:
            high = 106.00
            low = 105.50
            close = 105.90
        elif breakout and minute == 602:
            high = 106.25
            low = 105.80
            close = 106.20
        else:
            close = price + (close_price - open_price) / len(index)
            high = max(price, close) + 0.05
            low = min(price, close) - 0.05
        rows.append({"open": price, "high": high, "low": low, "close": close, "volume": 1000})
        price = close
    return pd.DataFrame(rows, index=index)


if __name__ == "__main__":
    unittest.main()
