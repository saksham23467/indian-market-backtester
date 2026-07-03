"""Stream :class:`~backtester.core.events.MarketEvent` from tick CSV / Parquet."""

from __future__ import annotations

import logging
from collections.abc import Iterable, Iterator
from datetime import date, datetime
from pathlib import Path
from typing import Any, Literal

import pandas as pd

from backtester.core.data_handler import DataHandler
from backtester.core.events import MarketEvent
from backtester.ticks.exceptions import TickEmptyDatasetError
from backtester.ticks.load import load_ticks
from backtester.ticks.resample import resample_ticks_to_ohlcv
from backtester.ticks.schema import CandleInterval

logger = logging.getLogger(__name__)

__all__ = ["TickDataHandler"]


class TickDataHandler(DataHandler):
    """Load tick trades, optionally resample to OHLCV, then stream chronologically.

    * **Raw ticks** (``resample_rule is None``): each row becomes one event with
      ``open=high=low=close=last_price`` and ``is_tick=True``. Use with
      :class:`~backtester.execution.simulator.ExecutionSimulator` configured for
      ``fill_reference="last_quote"`` for next-tick style fills.
    * **Resampled** (``resample_rule`` set): events are regular OHLCV bars;
      use ``fill_reference="bar_open"`` (default) for next-bar open fills.

    The :attr:`uses_quote_fills` flag is ``True`` only for raw tick streams so the
    runner can pick execution semantics automatically.
    """

    def __init__(
        self,
        path: str | Path,
        *,
        format: Literal["csv", "parquet", "auto"] = "auto",
        symbols: Iterable[str] | None = None,
        timezone: str = "Asia/Kolkata",
        resample_rule: CandleInterval | None = None,
        history_size: int = 512,
        start_date: date | None = None,
        end_date: date | None = None,
    ) -> None:
        self.path = Path(path)
        self.timezone = timezone
        self.resample_rule = resample_rule
        self.history_size = max(1, int(history_size))

        df = load_ticks(self.path, format=format, timezone=timezone)
        self._raw_ticks = resample_rule is None

        if resample_rule is not None:
            df = resample_ticks_to_ohlcv(df, resample_rule)
            self._frame_kind: Literal["ohlcv", "tick"] = "ohlcv"
        else:
            self._frame_kind = "tick"

        if start_date is not None:
            df = df[df["timestamp"].dt.date >= start_date].copy()
        if end_date is not None:
            df = df[df["timestamp"].dt.date <= end_date].copy()

        requested = (
            tuple(s.strip().upper() for s in symbols if s and s.strip())
            if symbols is not None
            else ()
        )
        if requested:
            df = df[df["symbol"].isin(requested)].copy()
            missing_syms = tuple(s for s in requested if s not in set(df["symbol"]))
            if missing_syms:
                raise TickEmptyDatasetError(
                    f"requested symbols not found in data: {sorted(missing_syms)!r}"
                )

        if df.empty:
            raise TickEmptyDatasetError(
                f"tick source {self.path!s} contained no rows after filtering "
                f"(symbols={requested!r})"
            )

        df = df.sort_values(["timestamp", "symbol"], kind="mergesort").reset_index(drop=True)
        self._frame = df
        self._symbols: tuple[str, ...] = tuple(sorted(df["symbol"].unique().tolist()))
        self._cursor = 0
        self._history: dict[str, list[MarketEvent]] = {s: [] for s in self._symbols}

    @property
    def symbols(self) -> tuple[str, ...]:
        return self._symbols

    @property
    def uses_quote_fills(self) -> bool:
        """True when streaming raw ticks (next observation quote-style fills)."""
        return self._raw_ticks

    @property
    def frame(self) -> pd.DataFrame:
        return self._frame

    def stream(self) -> Iterator[MarketEvent]:
        cols = self._frame.columns
        if self._frame_kind == "tick":
            has_bid = "bid" in cols
            has_ask = "ask" in cols
            has_bq = "bid_qty" in cols
            has_aq = "ask_qty" in cols
            has_oi = "oi" in cols
            for row in self._frame.itertuples(index=False):
                ev = self._tick_tuple_to_event(
                    row,
                    has_bid=has_bid,
                    has_ask=has_ask,
                    has_bq=has_bq,
                    has_aq=has_aq,
                    has_oi=has_oi,
                )
                self._record(ev)
                self._cursor += 1
                yield ev
        else:
            cols = self._frame.columns
            has_oi = "oi" in cols
            has_bid = "bid" in cols
            has_ask = "ask" in cols
            for row in self._frame.itertuples(index=False):
                ev = self._ohlcv_tuple_to_event(
                    row, has_oi=has_oi, has_bid=has_bid, has_ask=has_ask
                )
                self._record(ev)
                self._cursor += 1
                yield ev

    def has_more(self) -> bool:
        return self._cursor < len(self._frame)

    def latest_bar(self, symbol: str) -> MarketEvent | None:
        history = self._history.get(symbol.upper())
        if not history:
            return None
        return history[-1]

    def latest_bars(self, symbol: str, n: int = 1) -> Iterable[MarketEvent]:
        if n <= 0:
            raise ValueError(f"n must be positive, got {n}")
        history = self._history.get(symbol.upper(), [])
        if not history:
            return ()
        return tuple(history[-n:])

    def reset(self) -> None:
        self._cursor = 0
        for symbol in self._history:
            self._history[symbol] = []

    def __len__(self) -> int:
        return len(self._frame)

    def __repr__(self) -> str:
        mode = "tick" if self._frame_kind == "tick" else f"ohlcv[{self.resample_rule}]"
        return (
            f"TickDataHandler(path={str(self.path)!r}, mode={mode}, rows={len(self._frame)}, "
            f"symbols={self._symbols})"
        )

    def _record(self, event: MarketEvent) -> None:
        history = self._history.setdefault(event.symbol, [])
        history.append(event)
        if len(history) > self.history_size:
            del history[: len(history) - self.history_size]

    def _tick_tuple_to_event(
        self,
        row: Any,
        *,
        has_bid: bool,
        has_ask: bool,
        has_bq: bool,
        has_aq: bool,
        has_oi: bool,
    ) -> MarketEvent:
        ts: datetime = row.timestamp
        if isinstance(ts, pd.Timestamp):
            ts = ts.to_pydatetime()
        lp = float(row.last_price)
        vol = float(row.volume)
        bid = float(row.bid) if has_bid and pd.notna(getattr(row, "bid", None)) else None
        ask = float(row.ask) if has_ask and pd.notna(getattr(row, "ask", None)) else None
        bq = float(row.bid_qty) if has_bq and pd.notna(getattr(row, "bid_qty", None)) else None
        aq = float(row.ask_qty) if has_aq and pd.notna(getattr(row, "ask_qty", None)) else None
        oi = float(row.oi) if has_oi and pd.notna(getattr(row, "oi", None)) else None
        return MarketEvent(
            timestamp=ts,
            symbol=str(row.symbol),
            open=lp,
            high=lp,
            low=lp,
            close=lp,
            volume=vol,
            open_interest=oi,
            bid=bid,
            ask=ask,
            bid_qty=bq,
            ask_qty=aq,
            is_tick=True,
        )

    def _ohlcv_tuple_to_event(
        self,
        row: Any,
        *,
        has_oi: bool,
        has_bid: bool,
        has_ask: bool,
    ) -> MarketEvent:
        ts: datetime = row.timestamp
        if isinstance(ts, pd.Timestamp):
            ts = ts.to_pydatetime()
        oi = float(row.oi) if has_oi and pd.notna(getattr(row, "oi", None)) else None
        bid = float(row.bid) if has_bid and pd.notna(getattr(row, "bid", None)) else None
        ask = float(row.ask) if has_ask and pd.notna(getattr(row, "ask", None)) else None
        return MarketEvent(
            timestamp=ts,
            symbol=str(row.symbol),
            open=float(row.open),
            high=float(row.high),
            low=float(row.low),
            close=float(row.close),
            volume=float(row.volume),
            open_interest=oi,
            bid=bid,
            ask=ask,
            bid_qty=None,
            ask_qty=None,
            is_tick=False,
        )
