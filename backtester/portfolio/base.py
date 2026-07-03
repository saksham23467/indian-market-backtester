"""Abstract base class for portfolios."""

from __future__ import annotations

import logging
from abc import ABC, abstractmethod
from collections.abc import Iterable

from backtester.core.events import FillEvent, MarketEvent, OrderEvent, SignalEvent
from backtester.portfolio.position import Position

logger = logging.getLogger(__name__)

__all__ = ["Portfolio"]


class Portfolio(ABC):
    """Tracks cash, positions, and converts signals into orders.

    The portfolio is the bookkeeping component of the engine — it consumes
    :class:`SignalEvent` from :class:`~backtester.strategy.base.BaseStrategy` and
    :class:`FillEvent` from the executor, and emits :class:`OrderEvent` after sizing
    and risk checks.
    """

    @abstractmethod
    def on_signal(self, signal: SignalEvent) -> Iterable[OrderEvent]:
        """Convert a strategy signal into zero or more sized orders."""

    @abstractmethod
    def on_fill(self, fill: FillEvent) -> None:
        """Update cash, positions, and PnL after an order fill."""

    @abstractmethod
    def on_market(self, event: MarketEvent) -> None:
        """Mark positions to market on a new bar."""

    @property
    @abstractmethod
    def equity(self) -> float:
        """Current total equity (cash + mark-to-market value of positions)."""

    @property
    @abstractmethod
    def cash(self) -> float:
        """Current free cash balance (in INR)."""

    @property
    @abstractmethod
    def positions(self) -> dict[str, Position]:
        """Mapping of symbol to its open :class:`Position`."""
