"""Mutable order record used by the execution simulator."""

from __future__ import annotations

import uuid
from dataclasses import dataclass
from datetime import datetime

from backtester.core.events import OrderEvent, SignalEvent
from backtester.core.order_types import OrderSide, OrderStatus, OrderType

__all__ = ["Order"]


@dataclass(slots=True)
class Order:
    """Working order with fill tracking (not frozen — status updates in place).

    Use :meth:`from_signal` to build a market order from a strategy signal, or
    :meth:`from_order_event` when the portfolio emits an :class:`OrderEvent`.
    """

    order_id: str
    symbol: str
    side: OrderSide
    order_type: OrderType
    quantity: int
    status: OrderStatus = OrderStatus.NEW
    filled_quantity: int = 0
    average_fill_price: float = 0.0
    limit_price: float | None = None
    stop_price: float | None = None
    created_at: datetime | None = None
    strategy_id: str = ""

    @property
    def remaining_quantity(self) -> int:
        """Shares/contracts still to be filled."""
        return max(0, self.quantity - self.filled_quantity)

    def to_order_event(self, *, timestamp: datetime) -> OrderEvent:
        """Project this order into an :class:`OrderEvent` for the event bus."""
        return OrderEvent(
            timestamp=timestamp,
            symbol=self.symbol,
            order_type=self.order_type,
            side=self.side,
            quantity=self.quantity,
            limit_price=self.limit_price,
            stop_price=self.stop_price,
        )

    @classmethod
    def from_signal(
        cls,
        signal: SignalEvent,
        *,
        timestamp: datetime,
        order_type: OrderType = OrderType.MARKET,
    ) -> Order:
        """Build a new market-style order from a :class:`SignalEvent`."""
        side = _signal_side_to_order_side(signal.direction)
        qty = int(signal.quantity) if signal.quantity is not None else 1
        if qty < 1:
            qty = 1
        return cls(
            order_id=str(uuid.uuid4()),
            symbol=signal.symbol.upper(),
            side=side,
            order_type=order_type,
            quantity=qty,
            created_at=timestamp,
            strategy_id=signal.strategy_id,
        )

    @classmethod
    def from_order_event(cls, event: OrderEvent) -> Order:
        """Hydrate an :class:`Order` from a portfolio :class:`OrderEvent`."""
        return cls(
            order_id=str(uuid.uuid4()),
            symbol=event.symbol.upper(),
            side=OrderSide(str(event.side)),
            order_type=OrderType(str(event.order_type)),
            quantity=int(event.quantity),
            limit_price=event.limit_price,
            stop_price=event.stop_price,
            created_at=event.timestamp,
        )


def _signal_side_to_order_side(direction: str) -> OrderSide:
    if direction == "LONG":
        return OrderSide.BUY
    if direction in ("EXIT", "SHORT"):
        return OrderSide.SELL
    raise ValueError(f"unsupported signal direction: {direction!r}")
