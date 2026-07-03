"""Portfolio manager: cash, positions, PnL, histories, MTM, drawdown."""

from __future__ import annotations

import logging
from collections.abc import Iterable
from dataclasses import dataclass
from datetime import date, datetime

from backtester.core.events import FillEvent, MarketEvent, OrderEvent, SignalEvent
from backtester.core.order_types import OrderSide
from backtester.portfolio.base import Portfolio
from backtester.portfolio.position import Position

logger = logging.getLogger(__name__)

__all__ = ["PortfolioManager", "TradeRecord"]


@dataclass(frozen=True, slots=True)
class TradeRecord:
    """A closed or reduced leg that realised PnL."""

    timestamp: datetime
    symbol: str
    quantity: int
    side: OrderSide
    price: float
    realized_pnl: float
    commission: float
    slippage: float


class PortfolioManager(Portfolio):
    """Tracks capital, cash, positions, PnL, histories, and risk metrics.

    Mark-to-market uses the ``close`` of each :class:`MarketEvent` for that
    symbol; other symbols keep their last observed mark until the next bar.
    """

    def __init__(self, *, initial_capital: float) -> None:
        if initial_capital <= 0:
            raise ValueError(f"initial_capital must be positive, got {initial_capital}")
        self.initial_capital = float(initial_capital)
        self._cash = float(initial_capital)
        self._positions: dict[str, Position] = {}
        self._realized_pnl: float = 0.0
        self._order_history: list[OrderEvent] = []
        self._fill_history: list[FillEvent] = []
        self._trade_history: list[TradeRecord] = []
        self._equity_curve: list[tuple[datetime, float]] = []
        self._equity_eod: dict[date, float] = {}
        self._peak_equity: float = float(initial_capital)
        self._max_drawdown: float = 0.0
        self._current_drawdown: float = 0.0
        # Model PnL from :class:`~backtester.options.multi_leg.OptionMultiLegBook`
        # (index strategies); updated each bar by :class:`~backtester.core.engine.BacktestEngine`.
        self._options_overlay: float = 0.0

    def set_options_overlay(self, value: float) -> None:
        """Mark-to-model cumulative options PnL (INR) folded into :meth:`total_equity`."""
        self._options_overlay = float(value)

    @property
    def options_overlay(self) -> float:
        """Last mark-to-model options book PnL (INR) included in :meth:`total_equity`."""
        return self._options_overlay

    @property
    def cash(self) -> float:
        return self._cash

    @property
    def positions(self) -> dict[str, Position]:
        return self._positions

    @property
    def realized_pnl(self) -> float:
        """Cumulative realised trading PnL (excludes fees; fees affect cash)."""
        return self._realized_pnl

    @property
    def order_history(self) -> list[OrderEvent]:
        return self._order_history

    @property
    def fill_history(self) -> list[FillEvent]:
        return self._fill_history

    @property
    def trade_history(self) -> list[TradeRecord]:
        return self._trade_history

    @property
    def equity_curve(self) -> list[tuple[datetime, float]]:
        return self._equity_curve

    def record_order(self, order: OrderEvent) -> None:
        """Append an order to :attr:`order_history` (for auditing / replay)."""
        self._order_history.append(order)

    def on_signal(self, signal: SignalEvent) -> Iterable[OrderEvent]:
        """Bookkeeping-only manager; strategies should size elsewhere."""
        return ()

    def on_fill(self, fill: FillEvent) -> None:
        """Apply cash movement, update position, histories, and realised PnL."""
        self._fill_history.append(fill)
        fees = fill.commission + fill.slippage
        notional = fill.fill_price * fill.quantity

        if fill.side == OrderSide.BUY:
            self._cash -= notional + fees
        else:
            self._cash += notional - fees

        pos = self._positions.get(fill.symbol)
        if pos is None:
            pos = Position(symbol=fill.symbol)
            self._positions[fill.symbol] = pos

        realized_delta = pos.apply_fill(fill)
        self._realized_pnl += realized_delta

        if not pos.is_flat:
            pos.last_price = float(fill.fill_price)

        if realized_delta != 0.0:
            self._trade_history.append(
                TradeRecord(
                    timestamp=fill.timestamp,
                    symbol=fill.symbol,
                    quantity=fill.quantity,
                    side=fill.side,
                    price=fill.fill_price,
                    realized_pnl=realized_delta,
                    commission=fill.commission,
                    slippage=fill.slippage,
                )
            )

        if pos.is_flat:
            del self._positions[fill.symbol]

    def on_market(self, event: MarketEvent) -> None:
        """Mark the event's symbol to ``close`` and refresh risk aggregates."""
        if event.symbol:
            pos = self._positions.get(event.symbol)
            if pos is not None:
                pos.last_price = float(event.close)

        eq = self.total_equity
        self._equity_curve.append((event.timestamp, eq))

        d = event.timestamp.date()
        self._equity_eod[d] = eq

        self._peak_equity = max(self._peak_equity, eq)
        if self._peak_equity > 0:
            self._current_drawdown = (self._peak_equity - eq) / self._peak_equity
        else:
            self._current_drawdown = 0.0
        self._max_drawdown = max(self._max_drawdown, self._current_drawdown)

    @property
    def unrealized_pnl(self) -> float:
        """Sum of open-position unrealised PnL at each symbol's last mark."""
        total = 0.0
        for pos in self._positions.values():
            total += pos.unrealised_pnl(pos.last_price)
        return total

    @property
    def equity(self) -> float:
        return self.total_equity

    @property
    def total_equity(self) -> float:
        """Cash plus signed mark-to-market value of all open positions."""
        mv = 0.0
        for pos in self._positions.values():
            mv += pos.market_value(pos.last_price)
        return self._cash + mv + self._options_overlay

    @property
    def daily_pnl(self) -> dict[date, float]:
        """Equity change per calendar day vs prior day's closing mark."""
        if not self._equity_eod:
            return {}
        days = sorted(self._equity_eod)
        out: dict[date, float] = {}
        prev = self.initial_capital
        for d in days:
            eod = self._equity_eod[d]
            out[d] = eod - prev
            prev = eod
        return out

    @property
    def current_drawdown(self) -> float:
        """Drawdown from peak equity to current equity (fraction, 0–1+)."""
        return self._current_drawdown

    @property
    def max_drawdown(self) -> float:
        """Maximum observed drawdown fraction over the backtest."""
        return self._max_drawdown

    def reset(self) -> None:
        """Reset all mutable run state (cash, positions, histories, curves)."""
        self._cash = float(self.initial_capital)
        self._positions.clear()
        self._realized_pnl = 0.0
        self._order_history.clear()
        self._fill_history.clear()
        self._trade_history.clear()
        self._equity_curve.clear()
        self._equity_eod.clear()
        self._peak_equity = float(self.initial_capital)
        self._max_drawdown = 0.0
        self._current_drawdown = 0.0
        self._options_overlay = 0.0
