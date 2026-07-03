"""Smoke tests for the event dataclasses."""

from __future__ import annotations

from dataclasses import FrozenInstanceError

import pytest

from backtester.core.events import (
    EventType,
    FillEvent,
    MarketEvent,
    OrderEvent,
    SignalEvent,
)


def test_event_types_unique() -> None:
    values = {e.value for e in EventType}
    assert values == {"MARKET", "SIGNAL", "ORDER", "FILL"}


def test_market_event_type_tag(market_event: MarketEvent) -> None:
    assert market_event.event_type is EventType.MARKET
    assert market_event.symbol == "RELIANCE"


def test_signal_event_type_tag(signal_event: SignalEvent) -> None:
    assert signal_event.event_type is EventType.SIGNAL


def test_signal_event_quantity_optional() -> None:
    from datetime import datetime
    from zoneinfo import ZoneInfo

    ev = SignalEvent(
        timestamp=datetime(2024, 1, 1, tzinfo=ZoneInfo("Asia/Kolkata")),
        strategy_id="S",
        symbol="X",
        direction="LONG",
        strength=1.0,
        quantity=100,
    )
    assert ev.quantity == 100
    ev2 = SignalEvent(
        timestamp=datetime(2024, 1, 1, tzinfo=ZoneInfo("Asia/Kolkata")),
        strategy_id="S",
        symbol="X",
        direction="EXIT",
    )
    assert ev2.quantity is None


def test_order_event_type_tag(order_event: OrderEvent) -> None:
    assert order_event.event_type is EventType.ORDER


def test_fill_event_type_tag(fill_event: FillEvent) -> None:
    assert fill_event.event_type is EventType.FILL
    assert fill_event.exchange in {"NSE", "BSE"}


def test_events_are_frozen(market_event: MarketEvent) -> None:
    with pytest.raises(FrozenInstanceError):
        market_event.symbol = "TCS"  # type: ignore[misc]
