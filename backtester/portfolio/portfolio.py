"""Default :class:`Portfolio` implementation."""

from __future__ import annotations

import logging
from collections.abc import Iterable
from datetime import datetime

from backtester.core.events import FillEvent, MarketEvent, OrderEvent, SignalEvent
from backtester.portfolio.base import Portfolio
from backtester.portfolio.position import Position
from backtester.portfolio.risk import RiskManager

logger = logging.getLogger(__name__)

__all__ = ["BasicPortfolio"]


class BasicPortfolio(Portfolio):
    """A straightforward cash-and-positions portfolio.

    All amounts are denominated in INR. Sizing is delegated to
    :class:`RiskManager`, which is responsible for converting a signal +
    desired weight into an integer quantity (lot-aware for F&O).
    """

    def __init__(
        self,
        *,
        initial_capital: float,
        risk_manager: RiskManager | None = None,
    ) -> None:
        if initial_capital <= 0:
            raise ValueError(f"initial_capital must be positive, got {initial_capital}")
        self.initial_capital = initial_capital
        self._cash = initial_capital
        self._positions: dict[str, Position] = {}
        self._equity_curve: list[tuple[datetime, float]] = []
        self.risk_manager: RiskManager = risk_manager or RiskManager()

    @property
    def cash(self) -> float:
        return self._cash

    @property
    def equity(self) -> float:
        raise NotImplementedError("BasicPortfolio.equity is not implemented yet.")

    @property
    def positions(self) -> dict[str, Position]:
        return self._positions

    @property
    def equity_curve(self) -> list[tuple[datetime, float]]:
        """Time series of ``(timestamp, equity)`` snapshots."""
        return self._equity_curve

    def on_signal(self, signal: SignalEvent) -> Iterable[OrderEvent]:
        raise NotImplementedError("BasicPortfolio.on_signal is not implemented yet.")

    def on_fill(self, fill: FillEvent) -> None:
        raise NotImplementedError("BasicPortfolio.on_fill is not implemented yet.")

    def on_market(self, event: MarketEvent) -> None:
        raise NotImplementedError("BasicPortfolio.on_market is not implemented yet.")
