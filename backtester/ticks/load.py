"""Load tick trades/quotes from CSV or Parquet into a normalised DataFrame."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Literal

import pandas as pd

from backtester.ticks.exceptions import (
    TickDataValidationError,
    TickEmptyDatasetError,
    TickMissingColumnsError,
)
from backtester.ticks.schema import TICK_OPTIONAL_COLUMNS, TICK_REQUIRED_COLUMNS

logger = logging.getLogger(__name__)

__all__ = ["load_tick_csv", "load_tick_parquet", "load_ticks"]


def _infer_format(path: Path) -> Literal["csv", "parquet"]:
    suf = path.suffix.lower()
    if suf in (".parquet", ".pq"):
        return "parquet"
    if suf in (".csv", ".txt"):
        return "csv"
    raise ValueError(f"Cannot infer tick format from suffix of {path!s}; pass format= explicitly.")


def load_tick_csv(path: str | Path, *, timezone: str = "Asia/Kolkata") -> pd.DataFrame:
    """Read a tick CSV and return a validated frame (see :func:`load_ticks`)."""
    return load_ticks(path, format="csv", timezone=timezone)


def load_tick_parquet(path: str | Path, *, timezone: str = "Asia/Kolkata") -> pd.DataFrame:
    """Read a tick Parquet file and return a validated frame (see :func:`load_ticks`)."""
    return load_ticks(path, format="parquet", timezone=timezone)


def load_ticks(
    path: str | Path,
    *,
    format: Literal["csv", "parquet", "auto"] = "auto",
    timezone: str = "Asia/Kolkata",
    timestamp_column: str = "timestamp",
) -> pd.DataFrame:
    """Load ticks from disk.

    Required columns (case-insensitive): ``timestamp``, ``symbol``,
    ``last_price``, ``volume``.

    Optional: ``bid``, ``ask``, ``bid_qty``, ``ask_qty``, ``oi``.
    """
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"tick file not found: {p}")

    fmt = format
    if fmt == "auto":
        fmt = _infer_format(p)

    if fmt == "csv":
        try:
            df = pd.read_csv(p)
        except pd.errors.EmptyDataError as exc:
            raise TickEmptyDatasetError(f"CSV is empty: {p}") from exc
    elif fmt == "parquet":
        try:
            df = pd.read_parquet(p)
        except ImportError as exc:  # pragma: no cover - env specific
            raise TickEmptyDatasetError(
                "reading parquet requires pyarrow or fastparquet; pip install pyarrow"
            ) from exc
    else:
        raise ValueError(f"unknown format: {fmt!r}")

    return _validate_tick_frame(df, timezone=timezone, timestamp_column=timestamp_column)


def _validate_tick_frame(
    df: pd.DataFrame,
    *,
    timezone: str,
    timestamp_column: str,
) -> pd.DataFrame:
    if df.empty:
        raise TickEmptyDatasetError("input dataframe contains zero rows")

    df = df.rename(columns={c: c.lower().strip() for c in df.columns})
    if timestamp_column != "timestamp" and timestamp_column.lower() in df.columns:
        df = df.rename(columns={timestamp_column.lower(): "timestamp"})

    available = tuple(df.columns)
    missing = tuple(c for c in TICK_REQUIRED_COLUMNS if c not in df.columns)
    if missing:
        raise TickMissingColumnsError(missing=missing, available=available)

    extras = [c for c in TICK_OPTIONAL_COLUMNS if c in df.columns]
    ordered = list(TICK_REQUIRED_COLUMNS) + extras
    df = df.loc[:, ordered].copy()

    df["symbol"] = df["symbol"].astype(str).str.strip().str.upper()

    ts = pd.to_datetime(df["timestamp"], errors="coerce", utc=False)
    if ts.isna().any():
        bad = df.index[ts.isna()].tolist()[:5]
        raise TickDataValidationError(f"failed to parse timestamps in rows {bad!r}")
    if getattr(ts.dt, "tz", None) is None:
        ts = ts.dt.tz_localize(timezone, nonexistent="shift_forward", ambiguous="NaT")
    else:
        ts = ts.dt.tz_convert(timezone)
    if ts.isna().any():
        raise TickDataValidationError("timestamps became NaT during timezone conversion")
    df["timestamp"] = ts

    df["last_price"] = pd.to_numeric(df["last_price"], errors="coerce")
    df["volume"] = pd.to_numeric(df["volume"], errors="coerce")
    for col in extras:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    bad = df["last_price"].isna() | df["volume"].isna()
    if bad.any():
        raise TickDataValidationError(
            f"non-numeric or missing last_price/volume in {int(bad.sum())} row(s)"
        )

    if (df["last_price"] <= 0).any():
        raise TickDataValidationError("last_price must be positive on all rows")

    if (df["volume"] < 0).any():
        raise TickDataValidationError("volume must be non-negative")

    for col in ("bid", "ask"):
        if col in df.columns:
            mask = df[col].notna() & (df[col] <= 0)
            if mask.any():
                raise TickDataValidationError(f"non-positive {col} where present")

    return df
