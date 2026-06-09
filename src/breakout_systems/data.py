from __future__ import annotations

from pathlib import Path

import pandas as pd


OHLCV_COLUMNS = ["open", "high", "low", "close", "volume"]


def load_csv(path: str | Path, symbol: str | None = None, tz: str = "America/New_York") -> pd.DataFrame:
    frame = pd.read_csv(path)
    if "datetime" not in frame.columns:
        raise ValueError(f"{path} must contain a datetime column")
    frame["datetime"] = pd.to_datetime(frame["datetime"], utc=False)
    frame = frame.set_index("datetime").sort_index()
    frame = normalize_ohlcv(frame, symbol=symbol or Path(path).stem.upper(), tz=tz)
    return frame


def load_csv_dir(path: str | Path, symbols: list[str] | None = None, tz: str = "America/New_York") -> dict[str, pd.DataFrame]:
    root = Path(path)
    wanted = {item.upper() for item in symbols} if symbols else None
    data: dict[str, pd.DataFrame] = {}
    for csv_path in sorted(root.glob("*.csv")):
        symbol = csv_path.stem.upper()
        if wanted and symbol not in wanted:
            continue
        data[symbol] = load_csv(csv_path, symbol=symbol, tz=tz)
    if not data:
        raise ValueError(f"No CSV files found in {root}")
    return data


def fetch_yahoo(symbols: list[str], start: str, end: str, interval: str = "1m", tz: str = "America/New_York") -> dict[str, pd.DataFrame]:
    try:
        import yfinance as yf
    except ImportError as exc:
        raise RuntimeError("Install the data extra first: pip install -e .[data]") from exc

    result: dict[str, pd.DataFrame] = {}
    for symbol in symbols:
        raw = yf.download(symbol, start=start, end=end, interval=interval, auto_adjust=False, prepost=True, progress=False)
        if raw.empty:
            continue
        if isinstance(raw.columns, pd.MultiIndex):
            raw.columns = raw.columns.get_level_values(0)
        raw = raw.rename(columns={col: col.lower() for col in raw.columns})
        raw = raw.rename(columns={"adj close": "adj_close"})
        result[symbol.upper()] = normalize_ohlcv(raw, symbol=symbol.upper(), tz=tz)
    if not result:
        raise ValueError("No Yahoo data returned")
    return result


def normalize_ohlcv(frame: pd.DataFrame, symbol: str, tz: str = "America/New_York") -> pd.DataFrame:
    missing = [col for col in OHLCV_COLUMNS if col not in frame.columns]
    if missing:
        raise ValueError(f"Missing OHLCV columns: {missing}")

    data = frame.copy()
    data.columns = [str(col).lower() for col in data.columns]
    data = data[OHLCV_COLUMNS].astype(float)
    data["volume"] = data["volume"].fillna(0.0)

    if data.index.tz is None:
        data.index = data.index.tz_localize(tz)
    else:
        data.index = data.index.tz_convert(tz)
    data = data[~data.index.duplicated(keep="last")].sort_index()
    data["symbol"] = symbol.upper()
    return data
