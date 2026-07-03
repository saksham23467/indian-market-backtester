"""Abstract broker API (paper and future live adapters)."""

from __future__ import annotations

from abc import ABC, abstractmethod

from backtester.core.events import MarketEvent, OrderEvent
from backtester.portfolio.position import Position

__all__ = ["BrokerInterface"]


class BrokerInterface(ABC):
    """Exchange / broker abstraction — submit orders and ingest market data.

    Implementations must not open real broker connections unless explicitly
    documented. :class:`~backtester.broker.paper.PaperBroker` is fully virtual.
    """

    @abstractmethod
    def submit_order(self, order: OrderEvent) -> str:
        """Risk-check and queue a virtual order.

        Returns the working order id (empty string if rejected before queueing).
        """

    @abstractmethod
    def cancel_order(self, order_id: str) -> bool:
        """Cancel a still-pending order by id. Returns ``True`` if removed."""

    @abstractmethod
    def on_quote(self, event: MarketEvent) -> None:
        """Ingest a tick or bar: match resting orders, mark-to-market, update risk."""

    @abstractmethod
    def account_equity(self) -> float:
        """Current total equity (cash + MTM positions)."""

    @abstractmethod
    def positions_snapshot(self) -> dict[str, Position]:
        """Copy of open positions keyed by symbol."""
