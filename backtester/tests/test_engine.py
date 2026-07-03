"""Smoke tests for the engine-level types (constructors / placeholder bodies)."""

from __future__ import annotations

import inspect

from backtester.core.engine import BacktestEngine
from backtester.core.event_queue import EventQueue


def test_backtest_engine_is_class() -> None:
    assert inspect.isclass(BacktestEngine)


def test_event_queue_is_class() -> None:
    assert inspect.isclass(EventQueue)


def test_engine_has_required_methods() -> None:
    for method in ("run", "step", "reset"):
        assert hasattr(BacktestEngine, method), f"BacktestEngine missing {method!r}"
