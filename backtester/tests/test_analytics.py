"""Smoke tests for the analytics package."""

from __future__ import annotations

from backtester.analytics import metrics
from backtester.analytics.performance import PerformanceReport


def test_metrics_callables_present() -> None:
    for name in (
        "sharpe_ratio",
        "sortino_ratio",
        "max_drawdown",
        "cagr",
        "calmar_ratio",
        "total_return",
        "equity_simple_returns",
        "trade_expectancy_stats",
        "profit_factor",
        "annualise_return",
        "annualise_volatility",
    ):
        assert callable(getattr(metrics, name))


def test_trading_constants() -> None:
    assert metrics.TRADING_DAYS_PER_YEAR == 252
    assert metrics.MINUTES_PER_SESSION == 375


def test_performance_report_construct() -> None:
    report = PerformanceReport(initial_capital=1_000_000.0, final_equity=1_100_000.0)
    assert report.initial_capital == 1_000_000.0
    assert report.final_equity == 1_100_000.0
    assert report.win_rate == 0.0
    assert report.hit_rate == 0.0
    assert report.extras == {}
