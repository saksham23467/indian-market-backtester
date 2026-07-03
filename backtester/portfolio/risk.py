"""Risk management — order review, sizing, and circuit breakers."""

from __future__ import annotations

import logging
import math
from collections.abc import Mapping
from dataclasses import dataclass, replace
from datetime import datetime, timedelta
from enum import StrEnum
from zoneinfo import ZoneInfo

from backtester.core.events import OrderEvent, SignalEvent
from backtester.core.order_types import OrderSide, OrderType
from backtester.portfolio.position import Position

logger = logging.getLogger(__name__)

IST = ZoneInfo("Asia/Kolkata")

__all__ = [
    "RiskAction",
    "RiskLimits",
    "RiskManager",
    "RiskReviewResult",
]


@dataclass(slots=True)
class RiskLimits:
    """Configurable risk thresholds.

    ``None`` disables a rule (except :attr:`square_off_hour_ist` /
    :attr:`square_off_minute_ist`, which always define the intraday cutoff).

    Attributes
    ----------
    max_position_size :
        Maximum absolute position quantity (shares/contracts) per symbol.
    max_capital_per_trade :
        Maximum notional (INR) per single order (``qty * reference_price``).
    max_daily_loss_pct :
        Halt new risk for the rest of the **IST calendar day** when
        ``(day_start_equity - equity) / day_start_equity`` reaches this fraction.
    max_total_drawdown_pct :
        Permanent session halt when ``(peak_equity - equity) / peak_equity``
        reaches this fraction (until :meth:`RiskManager.reset`).
    max_trades_per_day :
        Maximum **approved** orders per IST day (see :meth:`RiskManager.review_order`).
    consecutive_losses_for_cooldown :
        After this many realised losses in a row (see :meth:`RiskManager.record_fill`),
        start a cooldown window.
    cooldown_after_losses :
        Cooldown duration after consecutive losses trigger.
    square_off_hour_ist / square_off_minute_ist :
        From this clock time **onwards** (inclusive), only exposure-reducing
        orders are permitted for that symbol.
    default_order_quantity :
        Used by :meth:`RiskManager.size_order` when ``SignalEvent.quantity`` is ``None``.
    """

    max_position_size: int | None = None
    max_capital_per_trade: float | None = None
    max_daily_loss_pct: float | None = None
    max_total_drawdown_pct: float | None = None
    max_trades_per_day: int | None = None
    consecutive_losses_for_cooldown: int | None = None
    cooldown_after_losses: timedelta | None = None
    square_off_hour_ist: int = 15
    square_off_minute_ist: int = 20
    default_order_quantity: int = 1


class RiskAction(StrEnum):
    """Outcome of :meth:`RiskManager.review_order`."""

    APPROVE = "approve"
    REJECT = "reject"
    MODIFY = "modify"


@dataclass(slots=True)
class RiskReviewResult:
    """Result of pre-trade risk review."""

    action: RiskAction
    order: OrderEvent | None
    reason: str = ""

    @property
    def approved(self) -> bool:
        return self.action == RiskAction.APPROVE and self.order is not None

    @property
    def rejected(self) -> bool:
        return self.action == RiskAction.REJECT

    @property
    def modified(self) -> bool:
        return self.action == RiskAction.MODIFY

    @property
    def allows_execution(self) -> bool:
        """True when an order (original or clipped) may be sent."""
        return self.order is not None and self.action != RiskAction.REJECT


def _to_ist(ts: datetime) -> datetime:
    if ts.tzinfo is None:
        return ts.replace(tzinfo=IST)
    return ts.astimezone(IST)


def _signed_delta(side: OrderSide, quantity: int) -> int:
    return quantity if side is OrderSide.BUY else -quantity


def _order_reduces_exposure(side: OrderSide, quantity: int, pos_qty: int) -> bool:
    """Return True if the order moves |position| toward zero (or stays flat)."""
    if quantity <= 0:
        return False
    delta = _signed_delta(side, quantity)
    new_qty = pos_qty + delta
    return abs(new_qty) < abs(pos_qty) or (pos_qty != 0 and new_qty == 0)


def _max_qty_abs_position_after_order(
    pos_qty: int,
    side: OrderSide,
    requested: int,
    max_abs: int,
) -> int:
    """Maximum fill quantity in ``[0, requested]`` so ``abs(new_qty) <= max_abs``."""
    if max_abs < 0 or requested <= 0:
        return 0
    m = max_abs
    if side is OrderSide.BUY:
        # new = pos_qty + x, x in [0, requested]
        x_lo = max(0, -m - pos_qty)
        x_hi = min(requested, m - pos_qty)
    else:
        # new = pos_qty - x, x in [0, requested]
        x_lo = max(0, pos_qty - m)
        x_hi = min(requested, m + pos_qty)
    if x_lo > x_hi:
        return 0
    return x_hi


class RiskManager:
    """Reviews orders before execution and sizes signals into draft orders."""

    def __init__(self, limits: RiskLimits | None = None) -> None:
        self.limits = limits or RiskLimits()
        self._permanent_halt: bool = False
        self._daily_loss_halt: bool = False
        self._last_ist_date: object | None = None
        self._trades_today: int = 0
        self._consecutive_losses: int = 0
        self._cooldown_until_ist: datetime | None = None

    @property
    def tripped(self) -> bool:
        """True when a hard breaker fired (drawdown halt or daily loss halt)."""
        return self._permanent_halt or self._daily_loss_halt

    @property
    def permanent_halt(self) -> bool:
        return self._permanent_halt

    @property
    def daily_loss_halt(self) -> bool:
        return self._daily_loss_halt

    def reset(self) -> None:
        """Clear halts and session counters (e.g. between backtests)."""
        self._permanent_halt = False
        self._daily_loss_halt = False
        self._last_ist_date = None
        self._trades_today = 0
        self._consecutive_losses = 0
        self._cooldown_until_ist = None

    def update_session(self, timestamp: datetime) -> None:
        """Roll IST-day counters; clears daily loss halt on a new calendar day."""
        ist = _to_ist(timestamp)
        d = ist.date()
        if self._last_ist_date != d:
            self._last_ist_date = d
            self._trades_today = 0
            self._daily_loss_halt = False
            self._consecutive_losses = 0
            self._cooldown_until_ist = None

    def check_circuit_breakers(
        self,
        *,
        equity: float,
        peak_equity: float,
        day_start_equity: float | None = None,
    ) -> bool:
        """Update halt flags; return ``True`` if trading is halted (new risk blocked)."""
        if self._permanent_halt:
            return True

        lim = self.limits.max_total_drawdown_pct
        if lim is not None and peak_equity > 0 and equity <= peak_equity * (1.0 - lim):
            self._permanent_halt = True
            logger.warning("Max total drawdown exceeded; halting session.")
            return True

        if day_start_equity is not None and day_start_equity > 0:
            dlim = self.limits.max_daily_loss_pct
            if dlim is not None:
                loss_frac = (day_start_equity - equity) / day_start_equity
                if loss_frac >= dlim:
                    self._daily_loss_halt = True
                    logger.warning("Max daily loss exceeded; halting for the IST day.")
                    return True

        return self._permanent_halt or self._daily_loss_halt

    def record_fill(self, timestamp: datetime, realized_pnl_delta: float) -> None:
        """Update consecutive-loss streak and optional cooldown window."""
        self.update_session(timestamp)
        lim_n = self.limits.consecutive_losses_for_cooldown
        cool = self.limits.cooldown_after_losses
        if lim_n is None or cool is None:
            return
        if realized_pnl_delta < 0:
            self._consecutive_losses += 1
            if self._consecutive_losses >= lim_n:
                self._cooldown_until_ist = _to_ist(timestamp) + cool
                self._consecutive_losses = 0
                logger.info("Cooldown started until %s", self._cooldown_until_ist)
        elif realized_pnl_delta > 0:
            self._consecutive_losses = 0

    def _in_cooldown(self, timestamp: datetime) -> bool:
        if self._cooldown_until_ist is None:
            return False
        return _to_ist(timestamp) < self._cooldown_until_ist

    def _square_off_active(self, timestamp: datetime) -> bool:
        ist = _to_ist(timestamp)
        cutoff = ist.replace(
            hour=self.limits.square_off_hour_ist,
            minute=self.limits.square_off_minute_ist,
            second=0,
            microsecond=0,
        )
        return ist >= cutoff

    def review_order(
        self,
        order: OrderEvent,
        *,
        timestamp: datetime,
        equity: float,
        peak_equity: float,
        day_start_equity: float | None,
        positions: Mapping[str, Position],
        reference_price: float,
    ) -> RiskReviewResult:
        """Approve, clip (modify), or reject an order before it is sent for execution."""
        self.update_session(timestamp)

        if order.quantity <= 0:
            return RiskReviewResult(
                action=RiskAction.REJECT,
                order=None,
                reason="non_positive_quantity",
            )

        if self._permanent_halt:
            return RiskReviewResult(
                action=RiskAction.REJECT,
                order=None,
                reason="permanent_drawdown_halt",
            )

        self.check_circuit_breakers(
            equity=equity,
            peak_equity=peak_equity,
            day_start_equity=day_start_equity,
        )
        if self._permanent_halt or self._daily_loss_halt:
            return RiskReviewResult(
                action=RiskAction.REJECT,
                order=None,
                reason="circuit_breaker_tripped",
            )

        mx = self.limits.max_trades_per_day
        if mx is not None and self._trades_today >= mx:
            return RiskReviewResult(
                action=RiskAction.REJECT,
                order=None,
                reason="max_trades_per_day",
            )

        pos = positions.get(order.symbol)
        pos_qty = pos.quantity if pos is not None else 0

        if self._in_cooldown(timestamp) and not _order_reduces_exposure(
            order.side, order.quantity, pos_qty
        ):
            return RiskReviewResult(
                action=RiskAction.REJECT,
                order=None,
                reason="cooldown",
            )

        if self._square_off_active(timestamp) and not _order_reduces_exposure(
            order.side, order.quantity, pos_qty
        ):
            return RiskReviewResult(
                action=RiskAction.REJECT,
                order=None,
                reason="square_off_window",
            )

        if reference_price <= 0:
            return RiskReviewResult(
                action=RiskAction.REJECT,
                order=None,
                reason="invalid_reference_price",
            )

        q = order.quantity
        max_q = q
        mpos = self.limits.max_position_size
        if mpos is not None:
            max_q = min(
                max_q,
                _max_qty_abs_position_after_order(pos_qty, order.side, q, mpos),
            )
        mc = self.limits.max_capital_per_trade
        if mc is not None:
            max_q = min(max_q, math.floor(mc / reference_price))
        max_q = max(0, max_q)

        if max_q == 0:
            return RiskReviewResult(
                action=RiskAction.REJECT,
                order=None,
                reason="position_size_or_capital_cap",
            )

        if max_q < q:
            new_order = replace(order, quantity=max_q)
            self._trades_today += 1
            return RiskReviewResult(
                action=RiskAction.MODIFY,
                order=new_order,
                reason="clipped_to_risk_limits",
            )

        self._trades_today += 1
        return RiskReviewResult(action=RiskAction.APPROVE, order=order, reason="")

    def size_order(
        self,
        signal: SignalEvent,
        *,
        equity: float,
        last_price: float,
        existing: Position | None = None,
        timestamp: datetime | None = None,
    ) -> OrderEvent | None:
        """Convert a signal into a draft :class:`OrderEvent` (or ``None`` to skip)."""
        ts = timestamp or datetime.now(IST)
        self.update_session(ts)

        if self._permanent_halt or self._daily_loss_halt:
            return None
        if self._in_cooldown(ts) and (existing is None or existing.is_flat):
            return None

        if last_price <= 0:
            return None

        qty = signal.quantity
        if qty is None:
            qty = self.limits.default_order_quantity
        if qty <= 0:
            return None

        side: OrderSide
        if signal.direction == "EXIT":
            if existing is None or existing.is_flat:
                return None
            if existing.quantity > 0:
                side = OrderSide.SELL
                qty = min(qty, existing.quantity)
            else:
                side = OrderSide.BUY
                qty = min(qty, abs(existing.quantity))
        elif signal.direction == "LONG":
            side = OrderSide.BUY
        else:
            side = OrderSide.SELL

        return OrderEvent(
            timestamp=signal.timestamp,
            symbol=signal.symbol,
            order_type=OrderType.MARKET,
            side=side,
            quantity=qty,
        )
