"""Execution simulator: signals to orders, fills at next observation with slippage and liquidity caps."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from datetime import datetime
from typing import Literal

from backtester.core.events import FillEvent, MarketEvent, OrderEvent, SignalEvent
from backtester.core.order_types import OrderSide, OrderStatus, OrderType
from backtester.execution.order import Order
from backtester.execution.slippage import FixedBpsSlippage

__all__ = ["ExecutionBatch", "ExecutionSimulator", "FillReference"]

FillReference = Literal["bar_open", "last_quote"]


@dataclass(slots=True)
class ExecutionBatch:
    """Result of processing one :class:`MarketEvent` for execution."""

    fills: list[FillEvent] = field(default_factory=list)
    rejected: list[Order] = field(default_factory=list)


class ExecutionSimulator:
    """Simulate fills for market orders at the **next** market observation.

    Workflow:

    1. Call :meth:`enqueue_from_signal` (or :meth:`enqueue_from_order_event`) after
       the strategy / portfolio produces intent — orders are queued for the
       **following** :meth:`process_market_bar` whose timestamp is strictly after
       the order's ``created_at``.
    2. Call :meth:`process_market_bar` when a new bar or tick arrives. Pending
       market orders for that symbol fill at a **reference** price (see
       ``fill_reference``) after applying slippage (basis points). Fills may be
       partial when ``volume_participation * effective_volume`` caps executable
       size. For raw ticks with ``volume == 0``, a notional volume of ``1`` is used
       so small clips can still fill.
    3. Orders are **rejected** when effective volume is zero, the reference price
       is non‑finite or ``<= 0``, or when participation yields zero executable size
       while the order still has remaining quantity.

    Parameters
    ----------
    fill_reference :
        ``bar_open`` — reference is ``event.open`` (classic OHLCV backtests).
        ``last_quote`` — reference uses ``bid``/``ask`` when both are present and
        valid; otherwise a synthetic half-spread around ``event.close`` using
        ``synthetic_half_spread_bps`` (buys pay above mid, sells receive below).
    synthetic_half_spread_bps :
        Half-spread on each side of ``close`` when ``bid``/``ask`` are missing, in
        basis points (1 bps = 0.01 %).
    """

    def __init__(
        self,
        *,
        slippage_bps: float = 5.0,
        volume_participation: float = 0.25,
        exchange: str = "NSE",
        fill_reference: FillReference = "bar_open",
        synthetic_half_spread_bps: float = 5.0,
    ) -> None:
        if not 0.0 < volume_participation <= 1.0:
            raise ValueError("volume_participation must be in (0, 1]")
        if synthetic_half_spread_bps < 0:
            raise ValueError("synthetic_half_spread_bps must be non-negative")
        self._slippage = FixedBpsSlippage(bps=slippage_bps)
        self.volume_participation = volume_participation
        self.exchange = exchange
        self.fill_reference: FillReference = fill_reference
        self.synthetic_half_spread_bps = float(synthetic_half_spread_bps)
        self._next_open_orders: list[Order] = []

    @property
    def pending_orders(self) -> tuple[Order, ...]:
        """Orders waiting for a future bar's open (read-only snapshot)."""
        return tuple(self._next_open_orders)

    def signal_to_order_event(self, signal: SignalEvent, *, timestamp: datetime) -> OrderEvent:
        """Convert a :class:`SignalEvent` into an :class:`OrderEvent` (no queueing)."""
        return Order.from_signal(signal, timestamp=timestamp).to_order_event(timestamp=timestamp)

    def enqueue_from_signal(self, signal: SignalEvent, *, timestamp: datetime) -> Order:
        """Build an :class:`Order` from ``signal`` and queue it for the next open."""
        order = Order.from_signal(signal, timestamp=timestamp)
        self._next_open_orders.append(order)
        return order

    def enqueue_from_order_event(self, event: OrderEvent) -> Order:
        """Queue an :class:`Order` built from a portfolio :class:`OrderEvent`."""
        if OrderType(event.order_type) is not OrderType.MARKET:
            raise NotImplementedError("ExecutionSimulator currently supports MARKET orders only.")
        order = Order.from_order_event(event)
        self._next_open_orders.append(order)
        return order

    def process_market_bar(self, event: MarketEvent) -> ExecutionBatch:
        """Fill queued market orders for ``event.symbol`` at the configured reference."""
        batch = ExecutionBatch()
        if not self._next_open_orders:
            return batch

        vol = float(event.volume)
        if event.is_tick and vol <= 0.0:
            vol = 1.0

        kept: list[Order] = []
        for order in self._next_open_orders:
            if order.created_at is not None and event.timestamp <= order.created_at:
                kept.append(order)
                continue

            if order.symbol != event.symbol.upper():
                kept.append(order)
                continue
            if order.order_type is not OrderType.MARKET:
                kept.append(order)
                continue
            if order.status is OrderStatus.REJECTED:
                continue
            if order.remaining_quantity <= 0:
                continue

            oe = order.to_order_event(timestamp=event.timestamp)
            raw_ref = self._reference_price(event, oe)
            if not math.isfinite(raw_ref) or raw_ref <= 0.0:
                order.status = OrderStatus.REJECTED
                batch.rejected.append(order)
                continue

            if vol <= 0.0:
                order.status = OrderStatus.REJECTED
                batch.rejected.append(order)
                continue

            max_liq = int(vol * self.volume_participation)
            if max_liq <= 0:
                order.status = OrderStatus.REJECTED
                batch.rejected.append(order)
                continue

            fill_qty = min(order.remaining_quantity, max_liq)
            if fill_qty <= 0:
                order.status = OrderStatus.REJECTED
                batch.rejected.append(order)
                continue

            fill_price = self._slippage.adjust(raw_ref, oe)
            if not math.isfinite(fill_price) or fill_price <= 0.0:
                order.status = OrderStatus.REJECTED
                batch.rejected.append(order)
                continue

            slip_per_share = abs(fill_price - raw_ref)
            fill = self._record_fill(order, fill_qty, fill_price, slip_per_share, event.timestamp)
            batch.fills.append(fill)

            if order.remaining_quantity > 0:
                kept.append(order)

        self._next_open_orders = kept
        return batch

    def try_cancel_pending(self, order_id: str) -> bool:
        """Remove a pending market order by :attr:`Order.order_id` before it fills.

        Returns ``True`` if an order was removed. Partially filled orders are
        removed entirely (remaining quantity is cancelled).
        """
        before = len(self._next_open_orders)
        self._next_open_orders = [o for o in self._next_open_orders if o.order_id != order_id]
        return len(self._next_open_orders) < before

    def reset(self) -> None:
        """Clear queued orders (e.g. between backtest runs)."""
        self._next_open_orders.clear()

    def _reference_price(self, event: MarketEvent, oe: OrderEvent) -> float:
        if self.fill_reference == "bar_open":
            return float(event.open)
        return self._last_quote_reference(event, oe)

    def _last_quote_reference(self, event: MarketEvent, oe: OrderEvent) -> float:
        side = oe.side if isinstance(oe.side, OrderSide) else OrderSide(str(oe.side))
        bid = event.bid
        ask = event.ask
        mid = float(event.close)
        if (
            bid is not None
            and ask is not None
            and math.isfinite(bid)
            and math.isfinite(ask)
            and bid > 0.0
            and ask > 0.0
            and ask >= bid
        ):
            if side is OrderSide.BUY:
                return float(ask)
            return float(bid)
        half = self.synthetic_half_spread_bps / 10_000.0
        if side is OrderSide.BUY:
            return mid * (1.0 + half)
        return mid * (1.0 - half)

    def _record_fill(
        self,
        order: Order,
        qty: int,
        price: float,
        slip_per_share: float,
        ts: datetime,
    ) -> FillEvent:
        prev = order.filled_quantity
        new_total = prev + qty
        if prev == 0:
            order.average_fill_price = price
        else:
            order.average_fill_price = (
                order.average_fill_price * float(prev) + price * float(qty)
            ) / float(new_total)
        order.filled_quantity = new_total
        if order.filled_quantity >= order.quantity:
            order.status = OrderStatus.FILLED
        else:
            order.status = OrderStatus.PARTIALLY_FILLED

        return FillEvent(
            timestamp=ts,
            symbol=order.symbol,
            side=order.side,
            quantity=qty,
            fill_price=price,
            commission=0.0,
            slippage=slip_per_share * float(qty),
            exchange=self.exchange,
        )
