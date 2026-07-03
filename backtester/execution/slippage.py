"""Slippage models used by execution handlers."""

from __future__ import annotations

import logging
from abc import ABC, abstractmethod

from backtester.core.events import OrderEvent
from backtester.core.order_types import OrderSide

logger = logging.getLogger(__name__)

__all__ = ["FixedBpsSlippage", "SlippageModel"]


class SlippageModel(ABC):
    """Abstract slippage model.

    Given the reference price and an :class:`OrderEvent`, return the actual
    fill price after slippage.
    """

    @abstractmethod
    def adjust(self, reference_price: float, order: OrderEvent) -> float:
        """Return the slippage-adjusted fill price."""


class FixedBpsSlippage(SlippageModel):
    """Constant slippage expressed in basis points (1 bps = 0.01%).

    Buys are penalised upward, sells are penalised downward.
    """

    def __init__(self, bps: float = 5.0) -> None:
        if bps < 0:
            raise ValueError(f"bps must be non-negative, got {bps}")
        self.bps = bps

    def adjust(self, reference_price: float, order: OrderEvent) -> float:
        """Apply ``bps`` against ``reference_price`` (buys pay up, sells receive less)."""
        mult = self.bps / 10_000.0
        side = order.side if isinstance(order.side, OrderSide) else OrderSide(str(order.side))
        if side is OrderSide.BUY:
            return reference_price * (1.0 + mult)
        return reference_price * (1.0 - mult)
