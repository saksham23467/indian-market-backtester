"""Simulated :class:`ExecutionHandler` for backtesting."""

from __future__ import annotations

import logging

from backtester.core.events import FillEvent, OrderEvent
from backtester.execution.base import ExecutionHandler
from backtester.execution.costs import BrokerageModel, IndianBrokerageModel
from backtester.execution.slippage import FixedBpsSlippage, SlippageModel

logger = logging.getLogger(__name__)

__all__ = ["SimulatedExecutionHandler"]


class SimulatedExecutionHandler(ExecutionHandler):
    """Simulate fills against the latest market data with cost & slippage.

    Parameters
    ----------
    slippage :
        Slippage model used to adjust fill price (defaults to 5 bps fixed).
    brokerage :
        Cost model for brokerage / statutory charges (defaults to
        :class:`IndianBrokerageModel`).
    fill_on :
        Bar field used as the reference fill price. ``"close"`` is convenient
        for daily backtests; ``"open"`` of the next bar avoids look-ahead bias.
    """

    def __init__(
        self,
        *,
        slippage: SlippageModel | None = None,
        brokerage: BrokerageModel | None = None,
        fill_on: str = "close",
    ) -> None:
        self.slippage: SlippageModel = slippage or FixedBpsSlippage(bps=5.0)
        self.brokerage: BrokerageModel = brokerage or IndianBrokerageModel()
        self.fill_on = fill_on

    def execute_order(self, order: OrderEvent) -> FillEvent | None:
        raise NotImplementedError("SimulatedExecutionHandler.execute_order is not implemented yet.")
