# Breakout Systems v1.7 Backtester

Python framework for researching the TradingView Pine indicator `Breakout Systems v1.7` on intraday US equity data.

The framework separates the work into four parts:

- signal generation for S5, S5M, S7, H8, and S8 style setups
- event-driven intraday backtesting with stop, target, end-of-day exits, slippage, and fees
- portfolio/report aggregation by ticker, system, and direction
- recommendation scoring for daytrading research

This is research software, not trading advice. Use clean minute data, include delisted names where possible, and validate recommendations out of sample before relying on them.

## Install

```bash
pip install -e ".[dev,data]"
```

If you already have minute bars, `yfinance` is not required.

## Data Format

CSV files need these columns:

```text
datetime,open,high,low,close,volume
```

The timestamp can be timezone-aware. Naive timestamps are interpreted as `America/New_York`. Put one symbol per file and name the file `AAPL.csv`, `TSLA.csv`, etc.

## Run With Local CSV Data

```bash
breakout-backtest run --data-dir data/minute --symbols AAPL,TSLA,NVDA --output reports
```

## Run With Yahoo Finance

Yahoo usually limits reliable 1-minute history to recent sessions.

```bash
breakout-backtest run --symbols AAPL,TSLA,NVDA --start 2026-05-01 --end 2026-06-01 --output reports
```

## Outputs

The CLI writes:

- `trades.csv`: every simulated trade
- `summary_by_system.csv`: metrics by setup and direction
- `summary_by_symbol.csv`: metrics by ticker
- `recommendations.csv`: ranked research recommendations
- `recommendations.md`: human-readable notes

## Pine Mapping

The Python engine ports the trading logic from `breakout_systems_v1_7.pine` into a backtestable form:

- S5/S5M use the 5-minute compression box and E3 midpoint pullback fill state.
- S7 uses failed 5-minute breakout reversal logic.
- H8 builds the opening initial balance on 1-minute RTH bars and detects clean, trap, and retest breakouts.
- S8 detects gap-down extension shorts below the IB low.
- Prior-day value area is approximated from intraday volume profile bins for S8 context.

TradingView drawing, labels, tables, and alert UI behavior are intentionally not ported.

## Local Test

```bash
python -m unittest discover -s tests -v
```
