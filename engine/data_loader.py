"""
Data Loader - fetches and normalizes OHLCV data.

Supports:
- CCXT exchanges (optional dependency)
- CSV files with flexible timestamp formats (epoch seconds/ms/us/ns or ISO datetime)
"""

from pathlib import Path

import pandas as pd


def _parse_numeric_timestamps(numeric_series):
    """Parse numeric epoch timestamps with unit auto-detection by magnitude."""
    out = pd.Series(pd.NaT, index=numeric_series.index, dtype="datetime64[ns, UTC]")

    ns_mask = numeric_series >= 1e17
    us_mask = (numeric_series >= 1e14) & (numeric_series < 1e17)
    ms_mask = (numeric_series >= 1e11) & (numeric_series < 1e14)
    s_mask = numeric_series < 1e11

    if ns_mask.any():
        out.loc[ns_mask] = pd.to_datetime(numeric_series.loc[ns_mask], unit="ns", utc=True, errors="coerce")
    if us_mask.any():
        out.loc[us_mask] = pd.to_datetime(numeric_series.loc[us_mask], unit="us", utc=True, errors="coerce")
    if ms_mask.any():
        out.loc[ms_mask] = pd.to_datetime(numeric_series.loc[ms_mask], unit="ms", utc=True, errors="coerce")
    if s_mask.any():
        out.loc[s_mask] = pd.to_datetime(numeric_series.loc[s_mask], unit="s", utc=True, errors="coerce")

    return out


def parse_timestamps(series):
    """
    Parse timestamp series robustly:
    - ISO datetime strings
    - epoch numbers (seconds/ms/us/ns)
    - mixed string+numeric columns

    Returns timezone-naive UTC timestamps for consistent downstream behavior.
    """
    # First pass: standard datetime parsing (handles ISO/text datetime values)
    parsed = pd.to_datetime(series, utc=True, errors="coerce")

    # Second pass: numeric epoch parsing for anything unresolved
    numeric = pd.to_numeric(series, errors="coerce")
    numeric_mask = numeric.notna()
    if numeric_mask.any():
        numeric_parsed = _parse_numeric_timestamps(numeric.loc[numeric_mask])
        parsed.loc[numeric_parsed.index] = parsed.loc[numeric_parsed.index].fillna(numeric_parsed)

    if parsed.isna().all():
        raise ValueError("Could not parse timestamp column. Supported formats: ISO datetime or Unix epoch.")

    # Drop timezone while preserving UTC wall-clock values.
    return parsed.dt.tz_convert(None)


def _find_timestamp_column(df, timestamp_col=None):
    if timestamp_col and timestamp_col in df.columns:
        return timestamp_col

    candidates = [
        "timestamp",
        "time",
        "date",
        "datetime",
        "Date",
        "Timestamp",
        "Time",
    ]
    for col in candidates:
        if col in df.columns:
            return col

    # Fallback: first column
    return df.columns[0]


def load_csv(filepath, timestamp_col=None, start=None, end=None, fill_volume=True):
    """
    Load OHLCV data from CSV.

    Expected price columns: open, high, low, close (case-insensitive).
    Volume is optional when fill_volume=True.
    """
    df = pd.read_csv(filepath)
    ts_col = _find_timestamp_column(df, timestamp_col=timestamp_col)

    df[ts_col] = parse_timestamps(df[ts_col])
    df.set_index(ts_col, inplace=True)
    df.index.name = "timestamp"

    # Normalize column names
    df.columns = [c.lower() for c in df.columns]

    required = ["open", "high", "low", "close"]
    for col in required:
        if col not in df.columns:
            raise ValueError(f"Missing required column: {col}")

    if "volume" not in df.columns:
        if fill_volume:
            df["volume"] = 1.0
        else:
            raise ValueError("Missing required column: volume")

    df = df[["open", "high", "low", "close", "volume"]].astype(float)

    if start is not None:
        df = df[df.index >= pd.to_datetime(start)]
    if end is not None:
        df = df[df.index <= pd.to_datetime(end)]

    if df.empty:
        raise ValueError(f"No rows left after filters for {filepath}")

    print(f"Loaded {len(df)} candles from CSV: {df.index[0]} -> {df.index[-1]}")
    return df


def fetch_ohlcv(symbol="BTC/USDT", timeframe="1d", exchange_id="binance", limit=1000):
    """Fetch OHLCV data from a crypto exchange via CCXT (optional dependency)."""
    try:
        import ccxt  # optional
    except Exception as exc:
        raise RuntimeError(
            "ccxt is not installed. Install optional dependency with `pip install ccxt` "
            "or use load_csv() for offline/backfill workflows."
        ) from exc

    exchange_class = getattr(ccxt, exchange_id)
    exchange = exchange_class({"enableRateLimit": True})

    print(f"Fetching {symbol} {timeframe} from {exchange_id}...")
    raw = exchange.fetch_ohlcv(symbol, timeframe, limit=limit)

    df = pd.DataFrame(raw, columns=["timestamp", "open", "high", "low", "close", "volume"])
    df["timestamp"] = pd.to_datetime(df["timestamp"], unit="ms", utc=True).dt.tz_convert(None)
    df.set_index("timestamp", inplace=True)
    df = df.astype(float)

    print(f"Loaded {len(df)} candles: {df.index[0]} -> {df.index[-1]}")
    return df


def save_csv(df, filepath):
    """Save OHLCV DataFrame to CSV for reuse."""
    Path(filepath).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(filepath)
    print(f"Saved {len(df)} candles to {filepath}")
