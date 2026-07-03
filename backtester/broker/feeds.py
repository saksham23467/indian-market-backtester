"""Tick iterators for paper mode (CSV replay and in-process websocket mock)."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path
from typing import Literal

from backtester.core.events import MarketEvent
from backtester.ticks.handler import TickDataHandler

__all__ = ["iterate_paper_ticks", "mock_websocket_tick_replay"]


def iterate_paper_ticks(
    tick_path: Path,
    *,
    feed_type: Literal["csv", "websocket_mock"],
    symbols: list[str],
    timezone: str,
    format: Literal["auto", "csv", "parquet"] = "auto",
) -> Iterator[MarketEvent]:
    """Yield ticks from a CSV/Parquet file (``websocket_mock`` uses the same replay)."""
    _ = feed_type
    h = TickDataHandler(
        tick_path,
        format=format,
        symbols=symbols,
        timezone=timezone,
    )
    yield from h.stream()


def mock_websocket_tick_replay(events: list[MarketEvent]) -> Iterator[MarketEvent]:
    """Stand-in for a websocket client: replay pre-built events (tests / demos)."""
    yield from events
