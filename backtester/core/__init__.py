"""Core engine primitives: events, event queue, simulation clock, and the backtest orchestrator."""

from __future__ import annotations

from backtester.core.data_handler import DataHandler
from backtester.core.engine import BacktestEngine
from backtester.core.event_queue import EventQueue
from backtester.core.events import (
    Event,
    EventType,
    FillEvent,
    MarketEvent,
    OrderEvent,
    OrderSide,
    OrderStatus,
    OrderType,
    SignalEvent,
)

__all__ = [
    "BacktestEngine",
    "DataHandler",
    "Event",
    "EventQueue",
    "EventType",
    "FillEvent",
    "MarketEvent",
    "OrderEvent",
    "OrderSide",
    "OrderStatus",
    "OrderType",
    "SignalEvent",
]
