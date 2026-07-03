"""Event types that flow through the backtester's event-driven loop.

The engine is decoupled into independent components (``DataHandler``,
``Strategy``, ``Portfolio``, ``ExecutionHandler``) that communicate exclusively
by enqueueing immutable :class:`Event` instances onto an :class:`EventQueue`.

All events are :func:`dataclasses.dataclass` instances marked ``frozen=True``
and ``slots=True`` for cheap hashing/comparison and a small memory footprint.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from enum import StrEnum
from typing import Literal

from backtester.core.order_types import OrderSide, OrderStatus, OrderType

__all__ = [
    "Event",
    "EventType",
    "FillEvent",
    "MarketEvent",
    "OrderEvent",
    "OrderSide",
    "OrderStatus",
    "OrderType",
    "SignalDirection",
    "SignalEvent",
]


class EventType(StrEnum):
    """Discriminator used by the engine to route events to handlers."""

    MARKET = "MARKET"
    SIGNAL = "SIGNAL"
    ORDER = "ORDER"
    FILL = "FILL"


SignalDirection = Literal["LONG", "SHORT", "EXIT"]


@dataclass(frozen=True, slots=True)
class Event:
    """Common base for all events.

    Concrete subclasses should set :attr:`event_type` via ``field(default=...)``.
    """

    timestamp: datetime
    event_type: EventType


@dataclass(frozen=True, slots=True)
class MarketEvent(Event):
    """A new market-data observation (typically an OHLCV bar or tick).

    ``open_interest`` is populated for F&O instruments and left as ``None``
    for cash-segment equities and indices.

    For ticks, ``open``, ``high``, ``low``, and ``close`` are typically all set
    to the trade ``last_price``. Optional ``bid`` / ``ask`` (and sizes) support
    quote-aware simulated execution; :attr:`is_tick` marks raw tick rows versus
    aggregated candles.
    """

    symbol: str = ""
    open: float = 0.0
    high: float = 0.0
    low: float = 0.0
    close: float = 0.0
    volume: float = 0.0
    open_interest: float | None = None
    bid: float | None = None
    ask: float | None = None
    bid_qty: float | None = None
    ask_qty: float | None = None
    is_tick: bool = False
    event_type: EventType = field(default=EventType.MARKET, init=False)


@dataclass(frozen=True, slots=True)
class SignalEvent(Event):
    """A directional signal produced by a :class:`~backtester.strategy.BaseStrategy`.

    ``quantity`` is an optional hint for the portfolio (shares/contracts). When
    ``None``, the portfolio applies its own sizing rules.
    """

    strategy_id: str = ""
    symbol: str = ""
    direction: SignalDirection = "LONG"
    strength: float = 1.0
    quantity: int | None = None
    event_type: EventType = field(default=EventType.SIGNAL, init=False)


@dataclass(frozen=True, slots=True)
class OrderEvent(Event):
    """An order request emitted by the :class:`~backtester.portfolio.Portfolio`."""

    symbol: str = ""
    order_type: OrderType = OrderType.MARKET
    side: OrderSide = OrderSide.BUY
    quantity: int = 0
    limit_price: float | None = None
    stop_price: float | None = None
    event_type: EventType = field(default=EventType.ORDER, init=False)


@dataclass(frozen=True, slots=True)
class FillEvent(Event):
    """A fill report produced by the :class:`~backtester.execution.ExecutionHandler`.

    ``commission`` should aggregate brokerage, exchange fees, GST, STT/CTT,
    SEBI turnover, and stamp duty (see
    :class:`backtester.execution.costs.IndianBrokerageModel`).
    """

    symbol: str = ""
    side: OrderSide = OrderSide.BUY
    quantity: int = 0
    fill_price: float = 0.0
    commission: float = 0.0
    slippage: float = 0.0
    exchange: str = "NSE"
    event_type: EventType = field(default=EventType.FILL, init=False)
