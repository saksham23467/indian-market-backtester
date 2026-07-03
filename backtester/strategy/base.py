"""Abstract base class for trading strategies."""

from __future__ import annotations

import logging
from abc import ABC, abstractmethod
from collections.abc import Iterable

from backtester.core.events import FillEvent, MarketEvent, SignalEvent

logger = logging.getLogger(__name__)

__all__ = ["BaseStrategy", "Strategy"]


class BaseStrategy(ABC):
    """Abstract trading strategy with an explicit market / signal / fill lifecycle.

    Typical usage in a backtest loop:

    1. Call :meth:`on_market_event` for each new :class:`MarketEvent` (update
       indicators, bar history, etc.).
    2. Call :meth:`generate_signal` to retrieve zero or more :class:`SignalEvent`
       instances produced from the latest market state.
    3. After the execution layer reports fills, call :meth:`on_fill` so the
       strategy can reconcile position state.
    4. Call :meth:`reset` before a new run or walk-forward window.

    Subclasses should avoid I/O and unseeded randomness so backtests stay
    reproducible.
    """

    #: Stable identifier used by the engine to tag signals and orders.
    strategy_id: str = "BaseStrategy"

    @abstractmethod
    def on_market_event(self, event: MarketEvent) -> None:
        """Ingest a single market bar (OHLCV) and update internal state."""

    @abstractmethod
    def generate_signal(self) -> Iterable[SignalEvent]:
        """Return zero or more signals based on the current strategy state.

        Implementations may drain an internal queue populated during
        :meth:`on_market_event`, or compute signals lazily from stored history.
        """

    def on_fill(self, fill_event: FillEvent) -> None:
        """Notify the strategy that an order was filled.

        Override to track open positions, average price, or scale-in/out logic.
        Default implementation is a no-op.
        """

    def reset(self) -> None:
        """Clear bars, indicators, and any pending signals before a new run.

        Override in subclasses that hold mutable state.
        """

    def on_start(self) -> None:
        """Hook invoked once before the first market event."""

    def on_finish(self) -> None:
        """Hook invoked once after the last market event."""


# Backwards-compatible alias used elsewhere in the package.
Strategy = BaseStrategy
