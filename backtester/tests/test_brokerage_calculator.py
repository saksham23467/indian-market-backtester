"""Tests for :class:`BrokerageCalculator` and YAML-driven transaction costs."""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from backtester.config.schema import BacktestConfig, TransactionCostsConfig
from backtester.core.order_types import OrderSide
from backtester.execution.brokerage_calculator import (
    BrokerageCalculator,
    ProductType,
    TradePnLBreakdown,
    default_transaction_costs_dict,
)


class TestYamlAndDefaults:
    def test_from_optional_none_uses_defaults(self) -> None:
        a = BrokerageCalculator.from_optional_transaction_config(None)
        b = BrokerageCalculator.defaults()
        assert a._cfg.gst_rate == b._cfg.gst_rate

    def test_default_dict_validates(self) -> None:
        cfg = TransactionCostsConfig.model_validate(default_transaction_costs_dict())
        assert cfg.gst_rate == 0.18
        assert cfg.equity_delivery.stt_buy_rate == 0.001

    def test_from_yaml_overrides_gst(self, tmp_path: Path) -> None:
        d = default_transaction_costs_dict()
        d["gst_rate"] = 0.2
        path = tmp_path / "tc.yaml"
        path.write_text(yaml.dump({"transaction_costs": d}), encoding="utf-8")
        calc = BrokerageCalculator.from_yaml(path)
        assert calc._cfg.gst_rate == pytest.approx(0.2)


class TestExampleTrades:
    def test_equity_delivery_long_round_trip(self) -> None:
        calc = BrokerageCalculator.defaults()
        # Buy 100 @ 1000, sell 100 @ 1020 — gross +2000 before costs
        r = calc.round_trip_pnl(
            100,
            1000.0,
            1020.0,
            product_type=ProductType.EQUITY_DELIVERY,
            exchange="NSE",
            long=True,
        )
        assert isinstance(r, TradePnLBreakdown)
        assert r.gross_pnl == pytest.approx(2000.0)
        assert r.brokerage == 0.0
        assert r.taxes == pytest.approx(r.buy_leg.taxes + r.sell_leg.taxes)
        assert r.net_pnl == pytest.approx(r.gross_pnl - r.brokerage - r.taxes)

    def test_equity_intraday_brokerage_min_flat_and_pct(self) -> None:
        calc = BrokerageCalculator.defaults()
        line = calc.leg_costs(
            OrderSide.BUY,
            1,
            1_000_000.0,
            product_type=ProductType.EQUITY_INTRADAY,
            exchange="NSE",
        )
        turnover = 1_000_000.0
        pct = turnover * 0.0003
        assert line.brokerage == pytest.approx(min(20.0, pct))

    def test_futures_sell_leg_has_stt(self) -> None:
        calc = BrokerageCalculator.defaults()
        sell = calc.leg_costs(
            OrderSide.SELL,
            50,
            22_000.0,
            product_type=ProductType.FUTURES,
            exchange="NSE",
        )
        turnover = 50 * 22_000.0
        assert sell.stt == pytest.approx(turnover * 0.000125)

    def test_options_buy_no_stt_sell_has_stt(self) -> None:
        calc = BrokerageCalculator.defaults()
        buy = calc.leg_costs(
            OrderSide.BUY, 1, 150.0, product_type=ProductType.OPTIONS, exchange="NSE"
        )
        sell = calc.leg_costs(
            OrderSide.SELL, 1, 200.0, product_type=ProductType.OPTIONS, exchange="NSE"
        )
        assert buy.stt == 0.0
        assert sell.stt == pytest.approx(200.0 * 0.000625)

    def test_short_round_trip_gross(self) -> None:
        calc = BrokerageCalculator.defaults()
        r = calc.round_trip_pnl(
            10,
            entry_price=500.0,
            exit_price=480.0,
            product_type=ProductType.EQUITY_INTRADAY,
            long=False,
        )
        assert r.gross_pnl == pytest.approx(200.0)


class TestBacktestConfigTransactionCosts:
    def test_default_yaml_includes_transaction_costs(self) -> None:
        from backtester.config.loader import DEFAULT_CONFIG_PATH

        raw = yaml.safe_load(DEFAULT_CONFIG_PATH.read_text(encoding="utf-8"))
        cfg = BacktestConfig.model_validate(raw)
        assert cfg.transaction_costs is not None
        assert cfg.transaction_costs.equity_intraday.brokerage_flat_per_order == 20.0
