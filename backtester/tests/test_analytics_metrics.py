"""Unit tests for analytics metric helpers."""

from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import pytest

from backtester.analytics import metrics
from backtester.analytics.export import export_backtest_analytics
from backtester.analytics.performance import PerformanceReport
from backtester.core.events import FillEvent, MarketEvent, OrderEvent
from backtester.core.order_types import OrderSide, OrderType
from backtester.portfolio.manager import PortfolioManager

IST = ZoneInfo("Asia/Kolkata")


def test_max_drawdown_positive_fraction() -> None:
    eq = [100.0, 110.0, 105.0, 100.0, 95.0, 130.0]
    assert metrics.max_drawdown(eq) == pytest.approx(15.0 / 110.0)


def test_total_return() -> None:
    assert metrics.total_return([100.0, 150.0]) == pytest.approx(0.5)


def test_cagr_one_year_doubling() -> None:
    n = metrics.TRADING_DAYS_PER_YEAR + 1
    eq = [100.0 + i * (100.0 / metrics.TRADING_DAYS_PER_YEAR) for i in range(n)]
    assert eq[0] == pytest.approx(100.0)
    assert eq[-1] == pytest.approx(200.0)
    assert metrics.cagr(eq, periods_per_year=metrics.TRADING_DAYS_PER_YEAR) == pytest.approx(
        1.0, rel=1e-9
    )


def test_calmar_ratio() -> None:
    eq = [100.0] + [100.0 - i * 0.5 for i in range(1, 100)] + [200.0]
    c = metrics.calmar_ratio(eq, periods_per_year=252)
    assert c == pytest.approx(metrics.cagr(eq) / metrics.max_drawdown(eq))


def test_sharpe_ratio_positive_for_upward_drift() -> None:
    r = [0.001] * 200 + [-0.0005] * 52
    s = metrics.sharpe_ratio(r, periods_per_year=252)
    assert s > 0.0


def test_sortino_ratio_downside_only() -> None:
    r = [0.02, 0.01, -0.001, 0.015, -0.002, 0.01] * 40
    assert metrics.sortino_ratio(r, periods_per_year=252) > 0.0


def test_trade_expectancy_stats() -> None:
    pnls = [100.0, -40.0, 60.0, -20.0, 30.0]
    st = metrics.trade_expectancy_stats(pnls)
    assert st["num_trades"] == 5
    assert st["win_rate"] == pytest.approx(0.6)
    assert st["avg_win"] == pytest.approx(190.0 / 3.0)
    assert st["avg_loss"] == pytest.approx(-30.0)
    assert st["expectancy"] == pytest.approx(130.0 / 5.0)
    assert st["profit_factor"] == pytest.approx(190.0 / 60.0)


def test_profit_factor_infinite_when_no_losses() -> None:
    assert metrics.profit_factor([10.0, 5.0]) == float("inf")


def test_annualise_helpers() -> None:
    assert metrics.annualise_return(0.001, periods_per_year=252) == pytest.approx(0.252)
    assert metrics.annualise_volatility(0.01, periods_per_year=252) == pytest.approx(
        0.01 * 252**0.5
    )


def test_performance_report_from_portfolio_manager() -> None:
    pm = PortfolioManager(initial_capital=100_000.0)
    t0 = datetime(2025, 1, 1, 10, 0, tzinfo=IST)
    pm.on_fill(
        FillEvent(
            timestamp=t0,
            symbol="X",
            side=OrderSide.BUY,
            quantity=10,
            fill_price=100.0,
            commission=5.0,
            slippage=1.0,
        )
    )
    pm.on_fill(
        FillEvent(
            timestamp=t0 + timedelta(hours=1),
            symbol="X",
            side=OrderSide.SELL,
            quantity=10,
            fill_price=110.0,
            commission=5.0,
            slippage=1.0,
        )
    )
    for i in range(5):
        pm.on_market(
            MarketEvent(
                timestamp=t0 + timedelta(minutes=i),
                symbol="X",
                open=100.0,
                high=110.0,
                low=99.0,
                close=100.0 + i,
                volume=1.0,
            )
        )
    rep = PerformanceReport.from_portfolio(pm, periods_per_year=252)
    assert rep.num_trades == 1
    assert rep.brokerage_paid == pytest.approx(10.0)
    assert rep.slippage_paid == pytest.approx(2.0)
    assert rep.expectancy == pytest.approx(100.0)
    d = rep.to_dict()
    json.dumps(d, allow_nan=False)


def test_export_backtest_analytics_writes_files(tmp_path: Path) -> None:
    pm = PortfolioManager(initial_capital=50_000.0)
    ts = datetime(2025, 3, 3, 9, 15, tzinfo=IST)
    pm.record_order(
        OrderEvent(
            timestamp=ts,
            symbol="A",
            order_type=OrderType.MARKET,
            side=OrderSide.BUY,
            quantity=1,
        )
    )
    pm.on_fill(
        FillEvent(
            timestamp=ts,
            symbol="A",
            side=OrderSide.BUY,
            quantity=1,
            fill_price=100.0,
            commission=1.0,
            slippage=0.5,
        )
    )
    pm.on_market(
        MarketEvent(
            timestamp=ts,
            symbol="A",
            open=100.0,
            high=101.0,
            low=99.0,
            close=100.5,
            volume=10.0,
        )
    )
    out = export_backtest_analytics(pm, tmp_path, title="Test run", write_charts=False)
    assert (out / "trades.csv").exists()
    assert (out / "orders.csv").exists()
    assert (out / "fills.csv").exists()
    assert (out / "equity_curve.csv").exists()
    assert (out / "metrics.json").exists()
    assert (out / "report.html").exists()
    assert not (out / "equity_curve.png").exists()
    assert not (out / "drawdown.png").exists()
    html = (out / "report.html").read_text(encoding="utf-8")
    assert "Charts omitted" in html


def test_performance_report_to_dict_and_summary() -> None:
    r = PerformanceReport(
        start=datetime(2024, 1, 1, tzinfo=UTC),
        end=datetime(2024, 6, 1, tzinfo=UTC),
        initial_capital=100.0,
        final_equity=110.0,
        total_return=0.1,
        cagr=0.2,
        sharpe=1.0,
        sortino=1.2,
        calmar=0.5,
        max_drawdown=0.05,
        win_rate=0.55,
        avg_win=10.0,
        avg_loss=-5.0,
        expectancy=2.0,
        profit_factor=1.5,
        num_trades=20,
        brokerage_paid=3.0,
        slippage_paid=1.0,
    )
    d = r.to_dict()
    assert d["start"].startswith("2024")
    s = r.summary()
    assert "Sharpe" in s
    assert "Brokerage paid" in s
