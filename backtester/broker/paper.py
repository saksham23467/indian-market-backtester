"""Virtual broker: CSV / mock-websocket tick replay, simulated fills, risk, logs."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import replace
from datetime import datetime
from zoneinfo import ZoneInfo

from backtester.broker.interface import BrokerInterface
from backtester.broker.logs import PaperLogWriter
from backtester.core.events import FillEvent, MarketEvent, OrderEvent
from backtester.execution.brokerage_calculator import BrokerageCalculator, ProductType
from backtester.execution.simulator import ExecutionSimulator
from backtester.portfolio.manager import PortfolioManager
from backtester.portfolio.position import Position
from backtester.portfolio.risk import RiskManager

__all__ = ["PaperBroker"]


def _product_from_string(name: str) -> ProductType:
    return ProductType(name)


class PaperBroker(BrokerInterface):
    """Simulated broker: queues market orders, fills on subsequent quotes, MTM PnL.

    Uses :class:`~backtester.portfolio.manager.PortfolioManager`,
    :class:`~backtester.execution.simulator.ExecutionSimulator`, and
    :class:`~backtester.portfolio.risk.RiskManager` with the same semantics as
    :class:`~backtester.core.engine.BacktestEngine` for each tick.
    """

    def __init__(
        self,
        *,
        portfolio: PortfolioManager,
        execution: ExecutionSimulator,
        risk: RiskManager,
        brokerage: BrokerageCalculator | None = None,
        cost_product: str = "equity_intraday",
        exchange: str = "NSE",
        timezone: str = "Asia/Kolkata",
        log_writer: PaperLogWriter | None = None,
    ) -> None:
        self._portfolio = portfolio
        self._execution = execution
        self._risk = risk
        self._brokerage = brokerage
        self._product = _product_from_string(cost_product)
        self._exchange = exchange
        self._tz = ZoneInfo(timezone)
        self._log = log_writer
        self._peak_equity = float(portfolio.initial_capital)
        self._day_start_equity = float(portfolio.initial_capital)
        self._prev_equity = float(portfolio.initial_capital)
        self._cur_day: object | None = None
        self._last_event_ts: datetime | None = None
        self._last_close: dict[str, float] = {}
        self._on_fill: Callable[[FillEvent], None] | None = None

    def set_fill_listener(self, callback: Callable[[FillEvent], None] | None) -> None:
        """Notify a strategy after each fill is applied to the portfolio."""
        self._on_fill = callback

    @property
    def portfolio(self) -> PortfolioManager:
        return self._portfolio

    @property
    def risk(self) -> RiskManager:
        return self._risk

    @property
    def execution(self) -> ExecutionSimulator:
        return self._execution

    @property
    def peak_equity(self) -> float:
        return self._peak_equity

    @property
    def day_start_equity(self) -> float:
        return self._day_start_equity

    def reset(self) -> None:
        """Clear portfolio, queues, risk session state, and price cache."""
        self._portfolio.reset()
        self._execution.reset()
        self._risk.reset()
        self._peak_equity = float(self._portfolio.initial_capital)
        self._day_start_equity = float(self._portfolio.initial_capital)
        self._prev_equity = float(self._portfolio.initial_capital)
        self._cur_day = None
        self._last_event_ts = None
        self._last_close.clear()

    def account_equity(self) -> float:
        return float(getattr(self._portfolio, "total_equity", self._portfolio.equity))

    def positions_snapshot(self) -> dict[str, Position]:
        return dict(self._portfolio.positions)

    def submit_order(self, order: OrderEvent) -> str:
        ts = self._last_event_ts or order.timestamp
        eq = self.account_equity()
        ref = float(self._last_close.get(order.symbol.upper(), 0.0))
        if ref <= 0.0:
            if self._log:
                self._log.log_order_rejected(order, reason="no_reference_price_for_symbol")
            return ""
        res = self._risk.review_order(
            order,
            timestamp=ts,
            equity=eq,
            peak_equity=self._peak_equity,
            day_start_equity=self._day_start_equity,
            positions=self._portfolio.positions,
            reference_price=ref,
        )
        if not res.allows_execution or res.order is None:
            if self._log:
                self._log.log_order_rejected(order, reason=res.reason or "risk_reject")
            return ""
        ro = res.order
        if hasattr(self._portfolio, "record_order"):
            self._portfolio.record_order(ro)
        working = self._execution.enqueue_from_order_event(ro)
        if self._log:
            self._log.log_order_submitted(ro, broker_order_id=working.order_id)
        return working.order_id

    def cancel_order(self, order_id: str) -> bool:
        ok = self._execution.try_cancel_pending(order_id)
        if self._log:
            self._log.log_cancel(order_id, success=ok)
        return ok

    def on_quote(self, event: MarketEvent) -> None:
        """One market step: session roll, fills, MTM, circuit breakers, logging."""
        d = event.timestamp.astimezone(self._tz).date()
        if d != self._cur_day:
            self._cur_day = d
            self._day_start_equity = self._prev_equity

        self._risk.update_session(event.timestamp)

        batch = self._execution.process_market_bar(event)
        for fill in batch.fills:
            fill2 = self._apply_costs(fill)
            r0 = float(getattr(self._portfolio, "realized_pnl", 0.0))
            self._portfolio.on_fill(fill2)
            if self._on_fill is not None:
                self._on_fill(fill2)
            r1 = float(getattr(self._portfolio, "realized_pnl", 0.0))
            self._risk.record_fill(fill2.timestamp, r1 - r0)
            if self._log:
                self._log.log_fill(fill2)

        self._portfolio.on_market(event)

        eq = self.account_equity()
        self._peak_equity = max(self._peak_equity, eq)
        self._risk.check_circuit_breakers(
            equity=eq,
            peak_equity=self._peak_equity,
            day_start_equity=self._day_start_equity,
        )

        if event.symbol:
            self._last_close[event.symbol.upper()] = float(event.close)
        self._last_event_ts = event.timestamp

        if self._log:
            self._log.log_tick(event, equity=eq)

        self._prev_equity = eq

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
