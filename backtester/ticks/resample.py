"""Aggregate tick prints into OHLCV candles (1 / 3 / 5 / 15 minute)."""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING

import pandas as pd

from backtester.ticks.exceptions import TickEmptyDatasetError
from backtester.ticks.schema import CandleInterval

if TYPE_CHECKING:
    pass

logger = logging.getLogger(__name__)

__all__ = ["resample_ticks_to_ohlcv"]

_VALID: tuple[CandleInterval, ...] = ("1min", "3min", "5min", "15min")


def resample_ticks_to_ohlcv(
    df: pd.DataFrame,
    rule: CandleInterval,
    *,
    timestamp_column: str = "timestamp",
) -> pd.DataFrame:
    """Return a new frame with columns ``timestamp, symbol, open, high, low, close, volume``.

    Optional passthrough columns when present on input: ``bid``, ``ask`` (last in bucket),
    ``oi`` (last in bucket).

    Parameters
    ----------
    df :
        Tick frame from :mod:`backtester.ticks.load` (``last_price`` column required).
    rule :
        Pandas-compatible offset: ``1min``, ``3min``, ``5min``, or ``15min``.
    """
    if rule not in _VALID:
        raise ValueError(f"rule must be one of {_VALID}, got {rule!r}")

    if df.empty:
        raise TickEmptyDatasetError("cannot resample an empty tick frame")

    lc = {c.lower() for c in df.columns}
    need = {"timestamp", "symbol", "last_price", "volume"}
    if not need <= lc:
        missing = need - lc
        raise ValueError(f"tick frame missing columns for resample: {sorted(missing)}")

    work = df.copy()
    work.columns = [c.lower() for c in work.columns]

    parts: list[pd.DataFrame] = []
    for sym, g in work.groupby("symbol", sort=False):
        g = g.sort_values("timestamp").set_index("timestamp")
        lp = g["last_price"]
        rule_kw = {"label": "left", "closed": "left"}
        o = lp.resample(rule, **rule_kw).first()
        h = lp.resample(rule, **rule_kw).max()
        low = lp.resample(rule, **rule_kw).min()
        c = lp.resample(rule, **rule_kw).last()
        v = g["volume"].resample(rule, **rule_kw).sum()
        out = pd.DataFrame(
            {
                "open": o,
                "high": h,
                "low": low,
                "close": c,
                "volume": v,
            }
        )
        out = out.dropna(how="all", subset=["open", "high", "low", "close"])
        out = out.dropna(subset=["open", "close"])
        if "bid" in g.columns:
            out["bid"] = g["bid"].resample(rule, **rule_kw).last()
        if "ask" in g.columns:
            out["ask"] = g["ask"].resample(rule, **rule_kw).last()
        if "oi" in g.columns:
            out["oi"] = g["oi"].resample(rule, **rule_kw).last()
        out = out.reset_index()
        out.insert(1, "symbol", sym)
        parts.append(out)

    if not parts:
        raise TickEmptyDatasetError("resample produced no rows")

    merged = pd.concat(parts, axis=0, ignore_index=True)
    merged = merged.sort_values(["timestamp", "symbol"], kind="mergesort").reset_index(drop=True)

    if merged.empty:
        raise TickEmptyDatasetError("resample produced no rows")

    bad = (merged[["open", "high", "low", "close"]] <= 0).any(axis=1)
    if bad.any():
        raise TickEmptyDatasetError("resampled OHLC contains non-positive prices")

    bad_hl = merged["high"] < merged["low"]
    if bad_hl.any():
        raise TickEmptyDatasetError("resampled high < low")

    if (merged["volume"] < 0).any():
        raise TickEmptyDatasetError("resampled volume negative")

    return merged
