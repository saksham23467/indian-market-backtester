"""Indian-market transaction cost calculator with YAML-driven rate cards.

GST is applied on the statutory base ``brokerage + exchange_transaction + SEBI``
(standard discount-broker treatment). STT and stamp duty are **not** included
in the GST base.

All rates are expressed as **fractions** of turnover (e.g. ``0.001`` = 0.1 %)
unless noted as flat **INR per order** for brokerage.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from typing import Any, Self

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator

from backtester.core.order_types import OrderSide

__all__ = [
    "BrokerageCalculator",
    "CostLine",
    "ProductCostRates",
    "ProductType",
    "TradePnLBreakdown",
    "TransactionCostsConfig",
    "default_transaction_costs_dict",
]


class ProductType(StrEnum):
    """Cash / derivative product used to select the rate card."""

    EQUITY_DELIVERY = "equity_delivery"
    EQUITY_INTRADAY = "equity_intraday"
    FUTURES = "futures"
    OPTIONS = "options"


class ProductCostRates(BaseModel):
    """Per-product charge configuration (fractions of turnover unless noted)."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    brokerage_flat_per_order: float = Field(default=0.0, ge=0)
    brokerage_pct_on_turnover: float = Field(default=0.0, ge=0)
    use_min_of_flat_and_pct: bool = True
    stt_buy_rate: float = Field(default=0.0, ge=0)
    stt_sell_rate: float = Field(default=0.0, ge=0)
    exchange_txn_rate_nse: float = Field(default=0.0, ge=0)
    exchange_txn_rate_bse: float = Field(default=0.0, ge=0)
    stamp_duty_buy_rate: float = Field(default=0.0, ge=0)
    stamp_duty_sell_rate: float = Field(default=0.0, ge=0)


class TransactionCostsConfig(BaseModel):
    """Full transaction cost configuration (typically loaded from YAML)."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    gst_rate: float = Field(default=0.18, ge=0, le=1)
    sebi_inr_per_crore_turnover: float = Field(default=10.0, ge=0)
    equity_delivery: ProductCostRates
    equity_intraday: ProductCostRates
    futures: ProductCostRates
    options: ProductCostRates

    @model_validator(mode="after")
    def _all_products_present(self) -> TransactionCostsConfig:
        return self


@dataclass(frozen=True, slots=True)
class CostLine:
    """Itemised costs for a single buy or sell leg."""

    brokerage: float = 0.0
    stt: float = 0.0
    exchange_txn: float = 0.0
    sebi: float = 0.0
    gst: float = 0.0
    stamp_duty: float = 0.0

    @property
    def taxes(self) -> float:
        """All non-brokerage charges (STT, exchange, SEBI, GST, stamp)."""
        return self.stt + self.exchange_txn + self.sebi + self.gst + self.stamp_duty

    @property
    def total(self) -> float:
        """Brokerage plus all taxes and fees."""
        return self.brokerage + self.taxes


@dataclass(frozen=True, slots=True)
class TradePnLBreakdown:
    """Round-trip economics after Indian transaction costs."""

    gross_pnl: float
    brokerage: float
    taxes: float
    net_pnl: float
    buy_leg: CostLine
    sell_leg: CostLine

    @property
    def total_costs(self) -> float:
        return self.brokerage + self.taxes


def default_transaction_costs_dict() -> dict[str, Any]:
    """Default rate card (placeholders — verify against current circulars)."""
    return {
        "gst_rate": 0.18,
        "sebi_inr_per_crore_turnover": 10.0,
        "equity_delivery": {
            "brokerage_flat_per_order": 0.0,
            "brokerage_pct_on_turnover": 0.0,
            "use_min_of_flat_and_pct": True,
            "stt_buy_rate": 0.001,
            "stt_sell_rate": 0.001,
            "exchange_txn_rate_nse": 0.0000297,
            "exchange_txn_rate_bse": 0.0000375,
            "stamp_duty_buy_rate": 0.00015,
            "stamp_duty_sell_rate": 0.0,
        },
        "equity_intraday": {
            "brokerage_flat_per_order": 20.0,
            "brokerage_pct_on_turnover": 0.0003,
            "use_min_of_flat_and_pct": True,
            "stt_buy_rate": 0.0,
            "stt_sell_rate": 0.00025,
            "exchange_txn_rate_nse": 0.0000297,
            "exchange_txn_rate_bse": 0.0000375,
            "stamp_duty_buy_rate": 0.00003,
            "stamp_duty_sell_rate": 0.0,
        },
        "futures": {
            "brokerage_flat_per_order": 20.0,
            "brokerage_pct_on_turnover": 0.0003,
            "use_min_of_flat_and_pct": True,
            "stt_buy_rate": 0.0,
            "stt_sell_rate": 0.000125,
            "exchange_txn_rate_nse": 0.000019,
            "exchange_txn_rate_bse": 0.000019,
            "stamp_duty_buy_rate": 0.00002,
            "stamp_duty_sell_rate": 0.0,
        },
        "options": {
            "brokerage_flat_per_order": 20.0,
            "brokerage_pct_on_turnover": 0.0003,
            "use_min_of_flat_and_pct": True,
            "stt_buy_rate": 0.0,
            "stt_sell_rate": 0.000625,
            "exchange_txn_rate_nse": 0.00053,
            "exchange_txn_rate_bse": 0.00053,
            "stamp_duty_buy_rate": 0.00003,
            "stamp_duty_sell_rate": 0.0,
        },
    }


class BrokerageCalculator:
    """Compute brokerage, STT, exchange, SEBI, GST, and stamp for Indian products."""

    def __init__(self, config: TransactionCostsConfig) -> None:
        self._cfg = config

    @classmethod
    def from_config(cls, config: TransactionCostsConfig) -> Self:
        return cls(config)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Self:
        """Build from a plain dict (e.g. YAML root ``transaction_costs`` mapping)."""
        return cls(TransactionCostsConfig.model_validate(data))

    @classmethod
    def from_yaml(cls, path: str | Path) -> Self:
        """Load ``transaction_costs`` from a YAML file (root key or flat dict)."""
        path = Path(path)
        with path.open(encoding="utf-8") as fh:
            raw = yaml.safe_load(fh)
        if raw is None:
            raise ValueError(f"empty YAML: {path}")
        if "transaction_costs" in raw:
            raw = raw["transaction_costs"]
        return cls.from_dict(raw)

    @classmethod
    def defaults(cls) -> Self:
        """Calculator using the built-in placeholder rate card."""
        return cls.from_dict(default_transaction_costs_dict())

    @classmethod
    def from_optional_transaction_config(cls, cfg: TransactionCostsConfig | None) -> Self:
        """Use embedded defaults when ``cfg`` is ``None`` (e.g. YAML omitted the block)."""
        if cfg is None:
            return cls.defaults()
        return cls.from_config(cfg)

    def rates_for(self, product: ProductType) -> ProductCostRates:
        key = ProductType(product)
        if key is ProductType.EQUITY_DELIVERY:
            return self._cfg.equity_delivery
        if key is ProductType.EQUITY_INTRADAY:
            return self._cfg.equity_intraday
        if key is ProductType.FUTURES:
            return self._cfg.futures
        return self._cfg.options

    def leg_costs(
        self,
        side: OrderSide,
        quantity: int,
        price: float,
        *,
        product_type: ProductType,
        exchange: str = "NSE",
    ) -> CostLine:
        """All-in costs for one fill leg at ``price``."""
        qty = abs(int(quantity))
        turnover = float(qty) * float(price)
        if qty == 0 or turnover <= 0.0 or price <= 0.0:
            return CostLine()

        rates = self.rates_for(product_type)
        brokerage = _brokerage_inr(turnover, rates)
        ex_rate = (
            rates.exchange_txn_rate_nse
            if exchange.upper() == "NSE"
            else rates.exchange_txn_rate_bse
        )
        exchange_txn = turnover * ex_rate
        sebi = turnover * (self._cfg.sebi_inr_per_crore_turnover / 1e7)

        if side is OrderSide.BUY:
            stt = turnover * rates.stt_buy_rate
            stamp = turnover * rates.stamp_duty_buy_rate
        else:
            stt = turnover * rates.stt_sell_rate
            stamp = turnover * rates.stamp_duty_sell_rate

        gst_base = brokerage + exchange_txn + sebi
        gst = gst_base * self._cfg.gst_rate

        return CostLine(
            brokerage=brokerage,
            stt=stt,
            exchange_txn=exchange_txn,
            sebi=sebi,
            gst=gst,
            stamp_duty=stamp,
        )

    def round_trip_pnl(
        self,
        quantity: int,
        entry_price: float,
        exit_price: float,
        *,
        product_type: ProductType,
        exchange: str = "NSE",
        long: bool = True,
    ) -> TradePnLBreakdown:
        """Gross / brokerage / taxes / net for a simple two-leg round trip.

        * **Long** — buy at ``entry_price``, sell at ``exit_price``.
        * **Short** — sell at ``entry_price`` (open), buy at ``exit_price`` (cover).
        """
        q = abs(int(quantity))
        if q == 0:
            z = CostLine()
            return TradePnLBreakdown(
                gross_pnl=0.0,
                brokerage=0.0,
                taxes=0.0,
                net_pnl=0.0,
                buy_leg=z,
                sell_leg=z,
            )

        if long:
            gross = (exit_price - entry_price) * q
            buy_leg = self.leg_costs(
                OrderSide.BUY, q, entry_price, product_type=product_type, exchange=exchange
            )
            sell_leg = self.leg_costs(
                OrderSide.SELL, q, exit_price, product_type=product_type, exchange=exchange
            )
        else:
            gross = (entry_price - exit_price) * q
            buy_leg = self.leg_costs(
                OrderSide.BUY, q, exit_price, product_type=product_type, exchange=exchange
            )
            sell_leg = self.leg_costs(
                OrderSide.SELL, q, entry_price, product_type=product_type, exchange=exchange
            )

        brokerage = buy_leg.brokerage + sell_leg.brokerage
        taxes = buy_leg.taxes + sell_leg.taxes
        net = gross - brokerage - taxes
        return TradePnLBreakdown(
            gross_pnl=gross,
            brokerage=brokerage,
            taxes=taxes,
            net_pnl=net,
            buy_leg=buy_leg,
            sell_leg=sell_leg,
        )


def _brokerage_inr(turnover: float, rates: ProductCostRates) -> float:
    flat = rates.brokerage_flat_per_order
    pct = rates.brokerage_pct_on_turnover * turnover
    if rates.use_min_of_flat_and_pct and flat > 0 and rates.brokerage_pct_on_turnover > 0:
        return min(flat, pct)
    if flat > 0 and rates.brokerage_pct_on_turnover > 0 and not rates.use_min_of_flat_and_pct:
        return flat + pct
    if flat > 0:
        return flat
    return pct
