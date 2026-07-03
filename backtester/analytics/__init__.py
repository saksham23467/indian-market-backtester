"""Performance analytics: metrics, reporting, plotting, and export."""

from __future__ import annotations

from backtester.analytics.export import export_backtest_analytics
from backtester.analytics.metrics import (
    TRADING_DAYS_PER_YEAR,
    annualise_return,
    annualise_volatility,
    cagr,
    calmar_ratio,
    equity_simple_returns,
    max_drawdown,
    max_drawdown_series,
    profit_factor,
    sharpe_ratio,
    sortino_ratio,
    total_return,
    trade_expectancy_stats,
)
from backtester.analytics.performance import PerformanceReport
from backtester.analytics.plotting import plot_drawdown, plot_equity_curve, save_figure

__all__ = [
    "TRADING_DAYS_PER_YEAR",
    "PerformanceReport",
    "annualise_return",
    "annualise_volatility",
    "cagr",
    "calmar_ratio",
    "equity_simple_returns",
    "export_backtest_analytics",
    "max_drawdown",
    "max_drawdown_series",
    "plot_drawdown",
    "plot_equity_curve",
    "profit_factor",
    "save_figure",
    "sharpe_ratio",
    "sortino_ratio",
    "total_return",
    "trade_expectancy_stats",
]
