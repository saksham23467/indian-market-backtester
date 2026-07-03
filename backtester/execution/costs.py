"""Brokerage and statutory cost models for Indian equity / F&O markets.

The default rates encoded below are **placeholders** modelled on a typical
discount-broker (Zerodha / Upstox-style) tariff. They must be verified
against current SEBI / NSE / BSE / state-government circulars before use in
production research.

For a configurable, YAML-driven model with round-trip PnL breakdown, see
:class:`backtester.execution.brokerage_calculator.BrokerageCalculator`.
"""

from __future__ import annotations

import copy
import logging
from abc import ABC, abstractmethod
from typing import Final, Literal

from backtester.core.events import OrderEvent
from backtester.core.order_types import OrderSide
from backtester.execution.brokerage_calculator import (
    BrokerageCalculator,
    ProductType,
    default_transaction_costs_dict,
)

logger = logging.getLogger(__name__)

__all__ = [
    "BrokerageModel",
    "CostBreakdown",
    "IndianBrokerageModel",
    "Segment",
]

Segment = Literal["EQ_DELIVERY", "EQ_INTRADAY", "FUT", "OPT"]


def _segment_to_product(segment: Segment) -> ProductType:
    return {
        "EQ_DELIVERY": ProductType.EQUITY_DELIVERY,
        "EQ_INTRADAY": ProductType.EQUITY_INTRADAY,
        "FUT": ProductType.FUTURES,
        "OPT": ProductType.OPTIONS,
    }[segment]


class CostBreakdown:
    """Itemised statutory and brokerage costs for a single trade leg."""

    __slots__ = ("brokerage", "exchange_txn", "gst", "sebi_fee", "stamp_duty", "stt")

    def __init__(
        self,
        *,
        brokerage: float = 0.0,
        stt: float = 0.0,
        exchange_txn: float = 0.0,
        sebi_fee: float = 0.0,
        stamp_duty: float = 0.0,
        gst: float = 0.0,
    ) -> None:
        self.brokerage = brokerage
        self.stt = stt
        self.exchange_txn = exchange_txn
        self.sebi_fee = sebi_fee
        self.stamp_duty = stamp_duty
        self.gst = gst

    @property
    def total(self) -> float:
        return (
            self.brokerage
            + self.stt
            + self.exchange_txn
            + self.sebi_fee
            + self.stamp_duty
            + self.gst
        )


class BrokerageModel(ABC):
    """Abstract cost model for a brokerage tariff."""

    @abstractmethod
    def compute(
        self,
        order: OrderEvent,
        fill_price: float,
        *,
        segment: Segment,
        exchange: str = "NSE",
    ) -> CostBreakdown:
        """Return the full cost breakdown for a fill of ``order``."""


class IndianBrokerageModel(BrokerageModel):
    """Discount-broker style cost model backed by :class:`BrokerageCalculator`.

    ``flat_per_order`` / ``pct_per_order`` apply to intraday equity, futures,
    and options. Delivery equity brokerage is zero when ``delivery_brokerage_zero``
    is ``True``.
    """

    DEFAULT_FLAT_PER_ORDER: Final[float] = 20.0
    DEFAULT_PCT_PER_ORDER: Final[float] = 0.0003

    def __init__(
        self,
        *,
        flat_per_order: float = DEFAULT_FLAT_PER_ORDER,
        pct_per_order: float = DEFAULT_PCT_PER_ORDER,
        delivery_brokerage_zero: bool = True,
    ) -> None:
        self.flat_per_order = flat_per_order
        self.pct_per_order = pct_per_order
        self.delivery_brokerage_zero = delivery_brokerage_zero

    def _calculator(self) -> BrokerageCalculator:
        d = copy.deepcopy(default_transaction_costs_dict())
        if self.delivery_brokerage_zero:
            d["equity_delivery"]["brokerage_flat_per_order"] = 0.0
            d["equity_delivery"]["brokerage_pct_on_turnover"] = 0.0
        else:
            d["equity_delivery"]["brokerage_flat_per_order"] = self.flat_per_order
            d["equity_delivery"]["brokerage_pct_on_turnover"] = self.pct_per_order
        for key in ("equity_intraday", "futures", "options"):
            d[key]["brokerage_flat_per_order"] = self.flat_per_order
            d[key]["brokerage_pct_on_turnover"] = self.pct_per_order
        return BrokerageCalculator.from_dict(d)

    def compute(
        self,
        order: OrderEvent,
        fill_price: float,
        *,
        segment: Segment,
        exchange: str = "NSE",
    ) -> CostBreakdown:
        if order.quantity <= 0 or fill_price <= 0.0:
            return CostBreakdown()
        calc = self._calculator()
        line = calc.leg_costs(
            OrderSide(order.side),
            order.quantity,
            fill_price,
            product_type=_segment_to_product(segment),
            exchange=exchange,
        )
        return CostBreakdown(
            brokerage=line.brokerage,
            stt=line.stt,
            exchange_txn=line.exchange_txn,
            sebi_fee=line.sebi,
            stamp_duty=line.stamp_duty,
            gst=line.gst,
        )
