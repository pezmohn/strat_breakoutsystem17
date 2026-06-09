from __future__ import annotations

import argparse
from pathlib import Path

from .backtest import run_backtest
from .config import BacktestConfig, StrategyConfig
from .data import fetch_yahoo, load_csv, load_csv_dir
from .reporting import write_report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="breakout-backtest")
    subparsers = parser.add_subparsers(dest="command", required=True)
    run_parser = subparsers.add_parser("run", help="run a breakout systems backtest")
    run_parser.add_argument("--csv", help="single CSV file")
    run_parser.add_argument("--data-dir", help="directory with one SYMBOL.csv file per ticker")
    run_parser.add_argument("--symbol", help="symbol for --csv input")
    run_parser.add_argument("--symbols", help="comma-separated tickers for --data-dir or Yahoo")
    run_parser.add_argument("--start", help="Yahoo start date, for example 2026-05-01")
    run_parser.add_argument("--end", help="Yahoo end date, for example 2026-06-01")
    run_parser.add_argument("--output", default="reports", help="output directory")
    run_parser.add_argument("--risk-usd", type=float, default=25.0)
    run_parser.add_argument("--target-r", type=float, default=2.0)
    run_parser.add_argument("--min-trades", type=int, default=20)
    args = parser.parse_args(argv)

    if args.command == "run":
        symbols = _parse_symbols(args.symbols)
        strategy = StrategyConfig(risk_usd=args.risk_usd)
        backtest = BacktestConfig(target_r=args.target_r)
        if args.csv:
            data = load_csv(args.csv, symbol=args.symbol)
        elif args.data_dir:
            data = load_csv_dir(args.data_dir, symbols=symbols or None)
        else:
            if not symbols or not args.start or not args.end:
                parser.error("Yahoo mode requires --symbols, --start, and --end")
            data = fetch_yahoo(symbols, start=args.start, end=args.end)
        result = run_backtest(data, strategy, backtest)
        paths = write_report(result.trades, Path(args.output), min_trades=args.min_trades)
        print(f"Wrote {len(result.trades)} trades to {paths['trades']}")
        print(f"Recommendations: {paths['recommendations_md']}")
        return 0
    return 1


def _parse_symbols(raw: str | None) -> list[str]:
    if not raw:
        return []
    return [item.strip().upper() for item in raw.split(",") if item.strip()]


if __name__ == "__main__":
    raise SystemExit(main())
