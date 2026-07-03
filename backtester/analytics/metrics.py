"""Performance metrics for backtest equity curves and return series.

All functions accept sequences of floats and return Python ``float``.
Annualisation uses ``periods_per_year`` (default ``252`` trading days).
"""

from __future__ import annotations

import logging
import math
from collections.abc import Sequence
from typing import Final

logger = logging.getLogger(__name__)

__all__ = [
    "MINUTES_PER_SESSION",
    "TRADING_DAYS_PER_YEAR",
    "annualise_return",
    "annualise_volatility",
    "cagr",
    "calmar_ratio",
    "equity_simple_returns",
    "max_drawdown",
    "max_drawdown_series",
    "profit_factor",
    "sharpe_ratio",
    "sortino_ratio",
    "total_return",
    "trade_expectancy_stats",
]

TRADING_DAYS_PER_YEAR: Final[int] = 252
MINUTES_PER_SESSION: Final[int] = 375


def equity_simple_returns(equity: Sequence[float]) -> list[float]:
    """Bar-to-bar simple returns from an equity curve."""
    if len(equity) < 2:
        return []
    out: list[float] = []
    for i in range(1, len(equity)):
        prev = equity[i - 1]
        if prev == 0.0:
            out.append(0.0)
        else:
            out.append((equity[i] - prev) / prev)
    return out


def total_return(equity: Sequence[float]) -> float:
    """Total return ``E_T / E_0 - 1``."""
    if len(equity) < 2:
        return 0.0
    start, end = float(equity[0]), float(equity[-1])
    if start == 0.0:
        return 0.0
    return end / start - 1.0


def max_drawdown(equity: Sequence[float]) -> float:
    """Maximum peak-to-trough drawdown as a **positive** fraction (e.g. ``0.2`` = 20%)."""
    if len(equity) < 2:
        return 0.0
    peak = float(equity[0])
    max_dd = 0.0
    for raw in equity:
        e = float(raw)
        peak = max(peak, e)
        if peak > 0.0:
            max_dd = max(max_dd, (peak - e) / peak)
    return max_dd


def max_drawdown_series(equity: Sequence[float]) -> list[float]:
    """Running drawdown at each point as a positive fraction ``(peak - e) / peak``."""
    if not equity:
        return []
    peak = float(equity[0])
    out: list[float] = []
    for raw in equity:
        e = float(raw)
        peak = max(peak, e)
        out.append((peak - e) / peak if peak > 0.0 else 0.0)
    return out


def cagr(equity: Sequence[float], *, periods_per_year: int = TRADING_DAYS_PER_YEAR) -> float:
    """Compound annual growth rate from first to last equity.

    Uses ``len(equity) - 1`` as the number of elapsed periods, so one year
    corresponds to ``periods_per_year + 1`` equity samples.
    """
    if len(equity) < 2 or periods_per_year <= 0:
        return 0.0
    start, end = float(equity[0]), float(equity[-1])
    if start <= 0.0 or end <= 0.0:
        return 0.0
    years = (len(equity) - 1) / float(periods_per_year)
    if years <= 0.0:
        return 0.0
    return float((end / start) ** (1.0 / years) - 1.0)


def calmar_ratio(
    equity: Sequence[float],
    *,
    periods_per_year: int = TRADING_DAYS_PER_YEAR,
) -> float:
    """Calmar ratio: CAGR divided by maximum drawdown (positive fraction)."""
    dd = max_drawdown(equity)
    if dd < 1e-12:
        return 0.0
    return cagr(equity, periods_per_year=periods_per_year) / dd


def annualise_return(mean_return: float, *, periods_per_year: int = TRADING_DAYS_PER_YEAR) -> float:
    """Simple annualised mean return: ``mean * periods_per_year``."""
    return float(mean_return) * float(periods_per_year)


def annualise_volatility(
    std_return: float, *, periods_per_year: int = TRADING_DAYS_PER_YEAR
) -> float:
    """Annualise per-period return volatility (``std * sqrt(periods_per_year)``)."""
    return float(std_return) * math.sqrt(float(periods_per_year))


def sharpe_ratio(
    returns: Sequence[float],
    *,
    risk_free_rate: float = 0.0,
    periods_per_year: int = TRADING_DAYS_PER_YEAR,
) -> float:
    """Annualised Sharpe ratio of a per-period excess return series."""
    if len(returns) < 2:
        return 0.0
    xs = [float(r) - float(risk_free_rate) / float(periods_per_year) for r in returns]
    mean = sum(xs) / len(xs)
    var = sum((x - mean) ** 2 for x in xs) / (len(xs) - 1)
    std = math.sqrt(var)
    if std < 1e-12:
        return 0.0
    return (mean / std) * math.sqrt(float(periods_per_year))


def sortino_ratio(
    returns: Sequence[float],
    *,
    risk_free_rate: float = 0.0,
    periods_per_year: int = TRADING_DAYS_PER_YEAR,
) -> float:
    """Annualised Sortino ratio using downside deviation of returns below target.

    Target per period is ``risk_free_rate / periods_per_year``.
    """
    if len(returns) < 2:
        return 0.0
    target = float(risk_free_rate) / float(periods_per_year)
    excess = [float(r) - target for r in returns]
    mean = sum(excess) / len(excess)
    downs = [min(0.0, x) ** 2 for x in excess]
    downside_var = sum(downs) / (len(downs) - 1) if len(downs) > 1 else 0.0
    downside_std = math.sqrt(downside_var)
    if downside_std < 1e-12:
        return 0.0
    return (mean / downside_std) * math.sqrt(float(periods_per_year))


def trade_expectancy_stats(realized_pnls: Sequence[float]) -> dict[str, float | int]:
    """Win rate, averages, expectancy, profit factor, and trade count from PnL series."""
    pnls = [float(x) for x in realized_pnls]
    n = len(pnls)
    if n == 0:
        return {
            "num_trades": 0,
            "win_rate": 0.0,
            "avg_win": 0.0,
            "avg_loss": 0.0,
            "expectancy": 0.0,
            "profit_factor": 0.0,
        }
    wins = [p for p in pnls if p > 0.0]
    losses = [p for p in pnls if p < 0.0]
    gross_profit = sum(wins)
    gross_loss = sum(losses)
    win_rate = len(wins) / n
    avg_win = gross_profit / len(wins) if wins else 0.0
    avg_loss = gross_loss / len(losses) if losses else 0.0
    expectancy = sum(pnls) / n
    if gross_loss < 0.0:
        pf = gross_profit / abs(gross_loss)
    elif gross_profit > 0.0:
        pf = float("inf")
    else:
        pf = 0.0
    return {
        "num_trades": n,
        "win_rate": win_rate,
        "avg_win": avg_win,
        "avg_loss": avg_loss,
        "expectancy": expectancy,
        "profit_factor": pf,
    }


def profit_factor(realized_pnls: Sequence[float]) -> float:
    """Gross profit divided by absolute gross loss; ``inf`` if no losses with wins."""
    stats = trade_expectancy_stats(realized_pnls)
    return float(stats["profit_factor"])
