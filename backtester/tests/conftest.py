"""Shared pytest fixtures for the backtester test suite."""

from __future__ import annotations

import os
import sys
from datetime import datetime
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import pytest

from backtester.core.events import FillEvent, MarketEvent, OrderEvent, SignalEvent
from backtester.core.order_types import OrderSide, OrderType

collect_ignore: list[str] = []
if sys.platform == "darwin" and os.environ.get("RUN_DATA_TESTS", "").lower() not in (
    "1",
    "true",
    "yes",
):
    collect_ignore.extend(["test_data.py", "test_ticks.py"])


def pytest_ignore_collect(collection_path: Path, config: Any) -> bool | None:
    """Do not import ``test_data.py`` / ``test_ticks.py`` on macOS unless opted in.

    Pandas pulls in NumPy, whose Accelerate-linked self-test can segfault on
    some macOS Python builds during import. Linux CI still runs the modules.

    Set ``RUN_DATA_TESTS=1`` to collect them on Darwin anyway.
    """
    if collection_path.name not in ("test_data.py", "test_ticks.py"):
        return None
    if sys.platform != "darwin":
        return None
    if os.environ.get("RUN_DATA_TESTS", "").lower() in ("1", "true", "yes"):
        return None
    return True


IST = ZoneInfo("Asia/Kolkata")


@pytest.fixture
def ist_timestamp() -> datetime:
    """A deterministic IST timestamp inside NSE session hours."""
    return datetime(2024, 1, 2, 10, 30, tzinfo=IST)


@pytest.fixture
def market_event(ist_timestamp: datetime) -> MarketEvent:
    return MarketEvent(
        timestamp=ist_timestamp,
        symbol="RELIANCE",
        open=2500.0,
        high=2510.0,
        low=2495.0,
        close=2505.0,
        volume=1_000_000.0,
    )


@pytest.fixture
def signal_event(ist_timestamp: datetime) -> SignalEvent:
    return SignalEvent(
        timestamp=ist_timestamp,
        strategy_id="test",
        symbol="RELIANCE",
        direction="LONG",
        strength=1.0,
    )


@pytest.fixture
def order_event(ist_timestamp: datetime) -> OrderEvent:
    return OrderEvent(
        timestamp=ist_timestamp,
        symbol="RELIANCE",
        order_type=OrderType.MARKET,
        side=OrderSide.BUY,
        quantity=10,
    )


@pytest.fixture
def fill_event(ist_timestamp: datetime) -> FillEvent:
    return FillEvent(
        timestamp=ist_timestamp,
        symbol="RELIANCE",
        side=OrderSide.BUY,
        quantity=10,
        fill_price=2500.0,
    )
