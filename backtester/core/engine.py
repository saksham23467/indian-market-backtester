"""The :class:`BacktestEngine` orchestrates the event-driven simulation loop."""

from __future__ import annotations

import logging
from dataclasses import replace
from typing import TYPE_CHECKING

from backtester.core.event_queue import EventQueue
from backtester.core.events import FillEvent, MarketEvent
from backtester.execution.brokerage_calculator import BrokerageCalculator, ProductType
from backtester.execution.simulator import ExecutionSimulator
from backtester.portfolio.risk import RiskManager

if TYPE_CHECKING:
    from backtester.config.schema import BacktestConfig
    from backtester.core.data_handler import DataHandler
    from backtester.portfolio.base import Portfolio
    from backtester.strategy.base import BaseStrategy

logger = logging.getLogger(__name__)

__all__ = ["BacktestEngine"]


def _product_from_string(name: str) -> ProductType:
    return ProductType(name)


class BacktestEngine:
    """Drives the event loop:

    1. :class:`DataHandler` produces a :class:`MarketEvent`.
    2. :class:`~backtester.strategy.base.BaseStrategy` consumes it and may emit signals.
    3. :class:`ExecutionSimulator` fills queued market orders on the **next**
       observation (strictly later timestamp) at ``bar_open`` or ``last_quote``
       reference depending on configuration.
    4. :class:`RiskManager` approves or clips outbound orders from signals.
    5. :class:`Portfolio` records fills and marks to market on each bar.
    """

    def __init__(
        self,
        *,
        config: BacktestConfig,
        data_handler: DataHandler,
        strategy: BaseStrategy,
        portfolio: Portfolio,
        execution_handler: ExecutionSimulator,
        risk_manager: RiskManager | None = None,
        brokerage_calculator: BrokerageCalculator | None = None,
    ) -> None:
        self.config = config
        self.data_handler = data_handler
        self.strategy = strategy
        self.portfolio = portfolio
        self.execution_handler = execution_handler
        self.events: EventQueue = EventQueue()
        self.risk = risk_manager or RiskManager()
        self._brokerage = brokerage_calculator
        self._product = _product_from_string(config.execution.cost_product)
        self._exchange = config.market.exchange
        self._index_opt_last_spot: float | None = None

    def _sync_options_overlay(self, ev: MarketEvent) -> None:
        """Fold index-option book MTM into the portfolio when the strategy exposes a ``book``."""
        if not hasattr(self.portfolio, "set_options_overlay"):
            return
        book = getattr(self.strategy, "book", None)
        if book is None or not hasattr(book, "total_index_points"):
            self.portfolio.set_options_overlay(0.0)
            return
        exp = getattr(self.strategy, "_expiry", None)
        und = getattr(self.strategy, "_underlying", None)
        if exp is None or und is None:
            self.portfolio.set_options_overlay(0.0)
            return
        if str(ev.symbol).upper() == str(und).upper():
            self._index_opt_last_spot = float(ev.close)
        if self._index_opt_last_spot is None:
            self.portfolio.set_options_overlay(0.0)
            return
        pnl = book.total_index_points(
            self._index_opt_last_spot,
            ev.timestamp,
            exp,
            timezone=self.config.market.timezone,
        )
        self.portfolio.set_options_overlay(pnl)

    def _apply_costs(self, fill: FillEvent) -> FillEvent:
        if self._brokerage is None:
            return fill
        line = self._brokerage.leg_costs(
            fill.side,
            fill.quantity,
            fill.fill_price,
            product_type=self._product,
            exchange=self._exchange,
        )
        return replace(fill, commission=float(line.total))

    def run(self) -> None:
        """Run the backtest from the first bar until the data handler is exhausted."""
        self.reset()
        from zoneinfo import ZoneInfo

        tz = ZoneInfo(self.config.market.timezone)
        prev_equity = float(getattr(self.portfolio, "initial_capital", 0.0) or 0.0)
        cur_day: object | None = None
        day_start_equity = prev_equity
        peak_equity = prev_equity

        self.strategy.on_start()
        self._index_opt_last_spot = None

        for ev in self.data_handler.stream():
            d = ev.timestamp.astimezone(tz).date()
            if d != cur_day:
                cur_day = d
                day_start_equity = prev_equity

            self.risk.update_session(ev.timestamp)

            batch = self.execution_handler.process_market_bar(ev)
            for fill in batch.fills:
                fill2 = self._apply_costs(fill)
                r0 = float(getattr(self.portfolio, "realized_pnl", 0.0))
                self.portfolio.on_fill(fill2)
                self.strategy.on_fill(fill2)
                r1 = float(getattr(self.portfolio, "realized_pnl", 0.0))
                self.risk.record_fill(fill2.timestamp, r1 - r0)

            self.strategy.on_market_event(ev)
            self._sync_options_overlay(ev)
            self.portfolio.on_market(ev)

            eq = float(getattr(self.portfolio, "total_equity", self.portfolio.equity))
            peak_equity = max(peak_equity, eq)
            self.risk.check_circuit_breakers(
                equity=eq,
                peak_equity=peak_equity,
                day_start_equity=day_start_equity,
            )

            for sig in self.strategy.generate_signal():
                oe = self.execution_handler.signal_to_order_event(sig, timestamp=sig.timestamp)
                res = self.risk.review_order(
                    oe,
                    timestamp=ev.timestamp,
                    equity=eq,
                    peak_equity=peak_equity,
                    day_start_equity=day_start_equity,
                    positions=self.portfolio.positions,
                    reference_price=float(ev.close),
                )
                if res.allows_execution and res.order is not None:
                    ro = res.order
                    if hasattr(self.portfolio, "record_order"):
                        self.portfolio.record_order(ro)
                    self.execution_handler.enqueue_from_order_event(ro)

            prev_equity = float(getattr(self.portfolio, "total_equity", self.portfolio.equity))

        self.strategy.on_finish()

    def step(self) -> bool:
        """Advance the simulation by a single bar.

        Not implemented — use :meth:`run` for full replay.
        """
        raise NotImplementedError("BacktestEngine.step is not implemented yet.")

    def reset(self) -> None:
        """Reset all components to their initial state for a fresh run."""
        if hasattr(self.data_handler, "reset"):
            self.data_handler.reset()
        self.strategy.reset()
        if hasattr(self.portfolio, "reset"):
            self.portfolio.reset()
        self.execution_handler.reset()
        self.risk.reset()
        self._index_opt_last_spot = None

    def __repr__(self) -> str:
        return (
            f"BacktestEngine(strategy={type(self.strategy).__name__!r}, "
            f"data={type(self.data_handler).__name__!r}, "
            f"execution={type(self.execution_handler).__name__!r})"
        )
