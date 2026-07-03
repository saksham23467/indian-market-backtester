"""Aggregate performance reporting for completed backtests."""

from __future__ import annotations

from dataclasses import dataclass, field, fields
from datetime import datetime
from typing import Any

from . import metrics
from backtester.portfolio.base import Portfolio

__all__ = ["PerformanceReport"]


@dataclass(slots=True)
class PerformanceReport:
    """Summary statistics for a finished backtest run."""

    start: datetime | None = None
    end: datetime | None = None
    initial_capital: float = 0.0
    final_equity: float = 0.0
    total_return: float = 0.0
    cagr: float = 0.0
    sharpe: float = 0.0
    sortino: float = 0.0
    calmar: float = 0.0
    max_drawdown: float = 0.0
    win_rate: float = 0.0
    avg_win: float = 0.0
    avg_loss: float = 0.0
    expectancy: float = 0.0
    profit_factor: float = 0.0
    num_trades: int = 0
    brokerage_paid: float = 0.0
    slippage_paid: float = 0.0
    extras: dict[str, float] = field(default_factory=dict)

    @property
    def hit_rate(self) -> float:
        """Alias for :attr:`win_rate` (legacy name)."""
        return self.win_rate

    @classmethod
    def from_portfolio(
        cls,
        portfolio: Portfolio,
        *,
        periods_per_year: int = metrics.TRADING_DAYS_PER_YEAR,
        risk_free_rate: float = 0.0,
    ) -> PerformanceReport:
        """Build a report from a portfolio with analytics hooks (e.g. :class:`PortfolioManager`)."""
        curve = getattr(portfolio, "equity_curve", None)
        initial = float(getattr(portfolio, "initial_capital", 0.0) or 0.0)

        if curve:
            start, end = curve[0][0], curve[-1][0]
            eq_values = [float(e) for _, e in curve]
        else:
            timestamps = []
            eq_values = [initial]
            start, end = None, None

        final_equity = float(eq_values[-1]) if eq_values else initial
        rets = metrics.equity_simple_returns(eq_values)
        pnls = [float(t.realized_pnl) for t in getattr(portfolio, "trade_history", []) or []]
        tstats = metrics.trade_expectancy_stats(pnls)

        brokerage = sum(float(f.commission) for f in getattr(portfolio, "fill_history", []) or [])
        slippage = sum(float(f.slippage) for f in getattr(portfolio, "fill_history", []) or [])

        pf = float(tstats["profit_factor"])
        opt_pnl = float(getattr(portfolio, "options_overlay", 0.0))
        extras: dict[str, float] = {
            "fees_paid": brokerage + slippage,
            "options_model_pnl": opt_pnl,
        }

        return cls(
            start=start,
            end=end,
            initial_capital=initial,
            final_equity=final_equity,
            total_return=metrics.total_return(eq_values),
            cagr=metrics.cagr(eq_values, periods_per_year=periods_per_year),
            sharpe=metrics.sharpe_ratio(
                rets, risk_free_rate=risk_free_rate, periods_per_year=periods_per_year
            ),
            sortino=metrics.sortino_ratio(
                rets, risk_free_rate=risk_free_rate, periods_per_year=periods_per_year
            ),
            calmar=metrics.calmar_ratio(eq_values, periods_per_year=periods_per_year),
            max_drawdown=metrics.max_drawdown(eq_values),
            win_rate=float(tstats["win_rate"]),
            avg_win=float(tstats["avg_win"]),
            avg_loss=float(tstats["avg_loss"]),
            expectancy=float(tstats["expectancy"]),
            profit_factor=pf,
            num_trades=int(tstats["num_trades"]),
            brokerage_paid=brokerage,
            slippage_paid=slippage,
            extras=extras,
        )

    def to_dict(self) -> dict[str, Any]:
        """Serialise to JSON-friendly primitives (ISO datetimes, no ``inf``)."""
        d: dict[str, Any] = {}
        for f in fields(self):
            v = getattr(self, f.name)
            if f.name == "extras":
                d[f.name] = {k: _json_number(x) for k, x in v.items()}
            elif isinstance(v, datetime):
                d[f.name] = v.isoformat()
            elif isinstance(v, float):
                d[f.name] = _json_number(v)
            else:
                d[f.name] = v
        return d

    def summary(self) -> str:
        """Pretty-printed multi-line summary suitable for CLI output."""
        lines = [
            f"Period: {self.start} → {self.end}",
            f"Initial capital: {self.initial_capital:,.2f}",
            f"Final equity:    {self.final_equity:,.2f}",
            f"Total return:    {self.total_return * 100:.2f}%",
            f"CAGR:            {self.cagr * 100:.2f}%",
            f"Sharpe:          {self.sharpe:.3f}",
            f"Sortino:         {self.sortino:.3f}",
            f"Max drawdown:    {self.max_drawdown * 100:.2f}%",
            f"Calmar:          {self.calmar:.3f}",
            f"Win rate:        {self.win_rate * 100:.2f}%",
            f"Avg win / loss:  {self.avg_win:,.2f} / {self.avg_loss:,.2f}",
            f"Expectancy:      {self.expectancy:,.2f}",
            f"Profit factor:   {self.profit_factor if self.profit_factor != float('inf') else 'inf'}",
            f"Trades:          {self.num_trades}",
            f"Brokerage paid:  {self.brokerage_paid:,.2f}",
            f"Slippage paid:   {self.slippage_paid:,.2f}",
        ]
        omp = self.extras.get("options_model_pnl")
        if omp is not None and abs(float(omp)) > 1e-9:
            lines.append(f"Options model PnL:{float(omp):,.2f}  (mark-to-model index book; see docs)")
        return "\n".join(lines)


def _json_number(x: float) -> float | None:
    if x != x or x == float("inf") or x == float("-inf"):
        return None
    return x
