"""Execution simulation: fills, slippage, and Indian-market transaction costs."""

from __future__ import annotations

from backtester.core.order_types import OrderSide, OrderStatus, OrderType
from backtester.execution.base import ExecutionHandler
from backtester.execution.brokerage_calculator import (
    BrokerageCalculator,
    CostLine,
    ProductCostRates,
    ProductType,
    TradePnLBreakdown,
    TransactionCostsConfig,
    default_transaction_costs_dict,
)
from backtester.execution.costs import BrokerageModel, CostBreakdown, IndianBrokerageModel
from backtester.execution.order import Order
from backtester.execution.simulated import SimulatedExecutionHandler
from backtester.execution.simulator import ExecutionBatch, ExecutionSimulator
from backtester.execution.slippage import FixedBpsSlippage, SlippageModel

__all__ = [
    "BrokerageCalculator",
    "BrokerageModel",
    "CostBreakdown",
    "CostLine",
    "ExecutionBatch",
    "ExecutionHandler",
    "ExecutionSimulator",
    "FixedBpsSlippage",
    "IndianBrokerageModel",
    "Order",
    "OrderSide",
    "OrderStatus",
    "OrderType",
    "ProductCostRates",
    "ProductType",
    "SimulatedExecutionHandler",
    "SlippageModel",
    "TradePnLBreakdown",
    "TransactionCostsConfig",
    "default_transaction_costs_dict",
]
