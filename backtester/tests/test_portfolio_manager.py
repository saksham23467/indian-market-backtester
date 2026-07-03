"""Tests for :class:`~backtester.portfolio.manager.PortfolioManager`."""

from __future__ import annotations

from datetime import datetime

import pytest

from backtester.core.events import FillEvent, MarketEvent, OrderEvent
from backtester.core.order_types import OrderSide, OrderType
from backtester.portfolio.manager import PortfolioManager


def _ts(day: int = 1, hour: int = 10) -> datetime:
    return datetime(2025, 6, day, hour, 0, 0)


def test_buy_opens_long_position() -> None:
    pm = PortfolioManager(initial_capital=100_000.0)
    f = FillEvent(
        timestamp=_ts(),
        symbol="RELIANCE",
        side=OrderSide.BUY,
        quantity=10,
        fill_price=2500.0,
        commission=0.0,
        slippage=0.0,
    )
    pm.on_fill(f)
    assert "RELIANCE" in pm.positions
    pos = pm.positions["RELIANCE"]
    assert pos.quantity == 10
    assert pos.avg_price == 2500.0
    assert pm.cash == 100_000.0 - 10 * 2500.0


def test_sell_closes_long_and_realized_pnl() -> None:
    pm = PortfolioManager(initial_capital=100_000.0)
    sym = "TCS"
    pm.on_fill(
        FillEvent(
            timestamp=_ts(),
            symbol=sym,
            side=OrderSide.BUY,
            quantity=100,
            fill_price=3500.0,
            commission=0.0,
            slippage=0.0,
        )
    )
    pm.on_fill(
        FillEvent(
            timestamp=_ts(hour=11),
            symbol=sym,
            side=OrderSide.SELL,
            quantity=100,
            fill_price=3600.0,
            commission=0.0,
            slippage=0.0,
        )
    )
    assert sym not in pm.positions
    assert pm.realized_pnl == pytest.approx(10_000.0)
    assert pm.cash == pytest.approx(100_000.0 + 10_000.0)
    assert len(pm.trade_history) == 1
    assert pm.trade_history[0].realized_pnl == pytest.approx(10_000.0)


def test_short_sell_opens_negative_position() -> None:
    pm = PortfolioManager(initial_capital=100_000.0)
    pm.on_fill(
        FillEvent(
            timestamp=_ts(),
            symbol="INFY",
            side=OrderSide.SELL,
            quantity=50,
            fill_price=1500.0,
            commission=0.0,
            slippage=0.0,
        )
    )
    pos = pm.positions["INFY"]
    assert pos.quantity == -50
    assert pos.avg_price == 1500.0
    assert pm.cash == 100_000.0 + 50 * 1500.0


def test_short_cover_realized_pnl() -> None:
    pm = PortfolioManager(initial_capital=100_000.0)
    sym = "INFY"
    pm.on_fill(
        FillEvent(
            timestamp=_ts(),
            symbol=sym,
            side=OrderSide.SELL,
            quantity=20,
            fill_price=200.0,
            commission=0.0,
            slippage=0.0,
        )
    )
    pm.on_fill(
        FillEvent(
            timestamp=_ts(hour=11),
            symbol=sym,
            side=OrderSide.BUY,
            quantity=20,
            fill_price=180.0,
            commission=0.0,
            slippage=0.0,
        )
    )
    assert sym not in pm.positions
    assert pm.realized_pnl == pytest.approx(400.0)


def test_unrealized_pnl_updates_on_market() -> None:
    pm = PortfolioManager(initial_capital=100_000.0)
    sym = "HDFC"
    pm.on_fill(
        FillEvent(
            timestamp=_ts(),
            symbol=sym,
            side=OrderSide.BUY,
            quantity=10,
            fill_price=100.0,
            commission=0.0,
            slippage=0.0,
        )
    )
    pm.on_market(
        MarketEvent(
            timestamp=_ts(hour=12),
            symbol=sym,
            open=100.0,
            high=110.0,
            low=99.0,
            close=110.0,
            volume=1.0,
        )
    )
    assert pm.unrealized_pnl == pytest.approx(100.0)
    assert pm.total_equity == pytest.approx(100_000.0 + 100.0)


def test_options_overlay_folds_into_total_equity_and_resets() -> None:
    pm = PortfolioManager(initial_capital=100_000.0)
    pm.set_options_overlay(-12_345.0)
    assert pm.options_overlay == pytest.approx(-12_345.0)
    assert pm.total_equity == pytest.approx(100_000.0 - 12_345.0)
    pm.reset()
    assert pm.options_overlay == pytest.approx(0.0)
    assert pm.total_equity == pytest.approx(100_000.0)


def test_cash_reduced_by_commission_and_slippage() -> None:
    pm = PortfolioManager(initial_capital=50_000.0)
    pm.on_fill(
        FillEvent(
            timestamp=_ts(),
            symbol="SBIN",
            side=OrderSide.BUY,
            quantity=100,
            fill_price=500.0,
            commission=20.0,
            slippage=5.0,
        )
    )
    assert pm.cash == pytest.approx(50_000.0 - 100 * 500.0 - 25.0)


def test_drawdown_from_peak_equity() -> None:
    pm = PortfolioManager(initial_capital=100_000.0)
    sym = "NIFTY"
    pm.on_fill(
        FillEvent(
            timestamp=_ts(day=1),
            symbol=sym,
            side=OrderSide.BUY,
            quantity=10,
            fill_price=100.0,
            commission=0.0,
            slippage=0.0,
        )
    )
    pm.on_market(
        MarketEvent(
            timestamp=_ts(day=1, hour=10),
            symbol=sym,
            open=100.0,
            high=120.0,
            low=99.0,
            close=120.0,
            volume=1.0,
        )
    )
    assert pm.total_equity == pytest.approx(100_000.0 + 10 * 20.0)
    assert pm.max_drawdown == pytest.approx(0.0)

    pm.on_market(
        MarketEvent(
            timestamp=_ts(day=1, hour=11),
            symbol=sym,
            open=120.0,
            high=120.0,
            low=90.0,
            close=90.0,
            volume=1.0,
        )
    )
    peak = 100_000.0 + 200.0
    eq = 100_000.0 - 100.0
    expected_dd = (peak - eq) / peak
    assert pm.current_drawdown == pytest.approx(expected_dd)
    assert pm.max_drawdown == pytest.approx(expected_dd)


def test_daily_pnl_uses_prior_close_equity() -> None:
    pm = PortfolioManager(initial_capital=10_000.0)
    sym = "ABC"
    pm.on_fill(
        FillEvent(
            timestamp=_ts(day=1),
            symbol=sym,
            side=OrderSide.BUY,
            quantity=1,
            fill_price=100.0,
            commission=0.0,
            slippage=0.0,
        )
    )
    pm.on_market(
        MarketEvent(
            timestamp=_ts(day=1, hour=15),
            symbol=sym,
            open=100.0,
            high=100.0,
            low=100.0,
            close=100.0,
            volume=1.0,
        )
    )
    d1 = _ts(day=1).date()
    assert pm.daily_pnl[d1] == pytest.approx(0.0)

    pm.on_market(
        MarketEvent(
            timestamp=_ts(day=2, hour=10),
            symbol=sym,
            open=100.0,
            high=110.0,
            low=100.0,
            close=110.0,
            volume=1.0,
        )
    )
    d2 = _ts(day=2).date()
    assert pm.daily_pnl[d2] == pytest.approx(10.0)


def test_fill_and_order_history() -> None:
    pm = PortfolioManager(initial_capital=1_000.0)
    o = OrderEvent(
        timestamp=_ts(),
        symbol="X",
        order_type=OrderType.MARKET,
        side=OrderSide.BUY,
        quantity=1,
    )
    pm.record_order(o)
    f = FillEvent(
        timestamp=_ts(),
        symbol="X",
        side=OrderSide.BUY,
        quantity=1,
        fill_price=100.0,
        commission=0.0,
        slippage=0.0,
    )
    pm.on_fill(f)
    assert pm.order_history == [o]
    assert pm.fill_history == [f]


def test_multi_symbol_only_event_symbol_remarked() -> None:
    pm = PortfolioManager(initial_capital=100_000.0)
    pm.on_fill(
        FillEvent(
            timestamp=_ts(),
            symbol="A",
            side=OrderSide.BUY,
            quantity=10,
            fill_price=100.0,
            commission=0.0,
            slippage=0.0,
        )
    )
    pm.on_fill(
        FillEvent(
            timestamp=_ts(),
            symbol="B",
            side=OrderSide.BUY,
            quantity=5,
            fill_price=200.0,
            commission=0.0,
            slippage=0.0,
        )
    )
    pm.on_market(
        MarketEvent(
            timestamp=_ts(hour=12),
            symbol="A",
            open=100.0,
            high=100.0,
            low=100.0,
            close=150.0,
            volume=1.0,
        )
    )
    assert pm.positions["A"].last_price == 150.0
    assert pm.positions["B"].last_price == 200.0
    assert pm.unrealized_pnl == pytest.approx(10 * (150.0 - 100.0))
