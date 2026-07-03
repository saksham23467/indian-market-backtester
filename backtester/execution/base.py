"""Abstract base class for execution handlers."""

from __future__ import annotations

import logging
from abc import ABC, abstractmethod

from backtester.core.events import FillEvent, OrderEvent

logger = logging.getLogger(__name__)

__all__ = ["ExecutionHandler"]


class ExecutionHandler(ABC):
    """Abstract executor that converts :class:`OrderEvent` into :class:`FillEvent`.

    Implementations should account for:

    * **Slippage** — see :class:`backtester.execution.slippage.SlippageModel`.
    * **Costs** — Indian brokerage, STT/CTT, GST, SEBI, stamp duty, exchange
      transaction charges (see
      :class:`backtester.execution.costs.IndianBrokerageModel`).
    * **Liquidity / market impact** — optional, depending on bar resolution.
    """

    @abstractmethod
    def execute_order(self, order: OrderEvent) -> FillEvent | None:
        """Attempt to fill ``order``; return a :class:`FillEvent` or ``None``."""
