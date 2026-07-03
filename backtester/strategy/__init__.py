"""Trading strategy base class and example implementations."""

from __future__ import annotations

from backtester.strategy.base import BaseStrategy, Strategy
from backtester.strategy.examples import (
    BuyAndHoldStrategy,
    MovingAverageCrossStrategy,
    SMACrossoverStrategy,
)
from backtester.strategy.momentum import MomentumRSIStrategy

__all__ = [
    "BaseStrategy",
    "BuyAndHoldStrategy",
    "MomentumRSIStrategy",
    "MovingAverageCrossStrategy",
    "SMACrossoverStrategy",
    "Strategy",
]
