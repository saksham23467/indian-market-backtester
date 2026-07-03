"""Order-related enums shared by events and execution."""

from __future__ import annotations

from enum import StrEnum

__all__ = ["OrderSide", "OrderStatus", "OrderType"]


class OrderSide(StrEnum):
    """Order side."""

    BUY = "BUY"
    SELL = "SELL"


class OrderType(StrEnum):
    """Order type."""

    MARKET = "MARKET"
    LIMIT = "LIMIT"
    STOP = "STOP"
    STOP_MARKET = "STOP_MARKET"


class OrderStatus(StrEnum):
    """Lifecycle status of an :class:`~backtester.execution.order.Order`."""

    NEW = "NEW"
    FILLED = "FILLED"
    PARTIALLY_FILLED = "PARTIALLY_FILLED"
    CANCELLED = "CANCELLED"
    REJECTED = "REJECTED"
