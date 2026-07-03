"""Smoke tests for the execution / cost modules."""

from __future__ import annotations

import inspect

import pytest

from backtester.execution.base import ExecutionHandler
from backtester.execution.costs import (
    BrokerageModel,
    CostBreakdown,
    IndianBrokerageModel,
)
from backtester.execution.simulated import SimulatedExecutionHandler
from backtester.execution.slippage import FixedBpsSlippage, SlippageModel


def test_execution_handler_is_abstract() -> None:
    assert inspect.isabstract(ExecutionHandler)


def test_simulated_subclasses_base() -> None:
    assert issubclass(SimulatedExecutionHandler, ExecutionHandler)


def test_brokerage_model_is_abstract() -> None:
    assert inspect.isabstract(BrokerageModel)


def test_indian_brokerage_subclasses_base() -> None:
    assert issubclass(IndianBrokerageModel, BrokerageModel)


def test_indian_brokerage_default_params() -> None:
    m = IndianBrokerageModel()
    assert m.flat_per_order == 20.0
    assert m.pct_per_order == 0.0003
    assert m.delivery_brokerage_zero is True


def test_indian_brokerage_compute_delivery_buy_leg() -> None:
    from datetime import datetime
    from zoneinfo import ZoneInfo

    from backtester.core.events import OrderEvent
    from backtester.core.order_types import OrderSide, OrderType

    m = IndianBrokerageModel()
    ts = datetime(2024, 1, 1, tzinfo=ZoneInfo("Asia/Kolkata"))
    order = OrderEvent(
        timestamp=ts,
        symbol="RELIANCE",
        order_type=OrderType.MARKET,
        side=OrderSide.BUY,
        quantity=100,
    )
    cb = m.compute(order, fill_price=2500.0, segment="EQ_DELIVERY", exchange="NSE")
    turnover = 100 * 2500.0
    assert cb.stt == pytest.approx(turnover * 0.001)
    assert cb.brokerage == 0.0
    assert cb.exchange_txn == pytest.approx(turnover * 0.0000297)
    assert cb.stamp_duty == pytest.approx(turnover * 0.00015)
    assert cb.gst > 0.0
    assert cb.total > 0.0


def test_cost_breakdown_total() -> None:
    cb = CostBreakdown(
        brokerage=20.0,
        stt=10.0,
        exchange_txn=1.0,
        sebi_fee=0.5,
        stamp_duty=2.0,
        gst=3.87,
    )
    assert cb.total == pytest.approx(20.0 + 10.0 + 1.0 + 0.5 + 2.0 + 3.87)


def test_slippage_model_is_abstract() -> None:
    assert inspect.isabstract(SlippageModel)


def test_fixed_bps_slippage_construct() -> None:
    s = FixedBpsSlippage(bps=10)
    assert s.bps == 10


def test_fixed_bps_rejects_negative() -> None:
    with pytest.raises(ValueError):
        FixedBpsSlippage(bps=-1)
