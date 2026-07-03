"""Tests for :class:`~backtester.portfolio.risk.RiskManager`."""

from __future__ import annotations

from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

from backtester.core.events import OrderEvent
from backtester.core.order_types import OrderSide, OrderType
from backtester.portfolio.position import Position
from backtester.portfolio.risk import RiskAction, RiskLimits, RiskManager, RiskReviewResult

IST = ZoneInfo("Asia/Kolkata")


def _ts(h: int = 10, m: int = 0) -> datetime:
    return datetime(2025, 6, 10, h, m, 0, tzinfo=IST)


def _review(
    rm: RiskManager,
    order: OrderEvent,
    *,
    equity: float = 1_000_000.0,
    peak: float = 1_000_000.0,
    day_start: float | None = 1_000_000.0,
    positions: dict[str, Position] | None = None,
    ref: float = 100.0,
    ts: datetime | None = None,
) -> RiskReviewResult:
    return rm.review_order(
        order,
        timestamp=ts or _ts(),
        equity=equity,
        peak_equity=peak,
        day_start_equity=day_start,
        positions=positions or {},
        reference_price=ref,
    )


def test_position_size_rejection_at_max_long() -> None:
    lim = RiskLimits(max_position_size=100)
    rm = RiskManager(limits=lim)
    pos = {"REL": Position(symbol="REL", quantity=100, avg_price=100.0)}
    order = OrderEvent(
        timestamp=_ts(),
        symbol="REL",
        order_type=OrderType.MARKET,
        side=OrderSide.BUY,
        quantity=1,
    )
    r = _review(rm, order, positions=pos, ref=100.0)
    assert r.action == RiskAction.REJECT
    assert r.reason == "position_size_or_capital_cap"
    assert not r.allows_execution


def test_daily_loss_halt_blocks_orders() -> None:
    lim = RiskLimits(max_daily_loss_pct=0.05, max_total_drawdown_pct=0.99)
    rm = RiskManager(limits=lim)
    day_start = 100_000.0
    equity = 94_000.0
    assert rm.check_circuit_breakers(
        equity=equity,
        peak_equity=100_000.0,
        day_start_equity=day_start,
    )
    assert rm.daily_loss_halt
    order = OrderEvent(
        timestamp=_ts(),
        symbol="X",
        order_type=OrderType.MARKET,
        side=OrderSide.BUY,
        quantity=10,
    )
    r = _review(
        rm,
        order,
        equity=equity,
        peak=100_000.0,
        day_start=day_start,
    )
    assert r.rejected
    assert r.reason == "circuit_breaker_tripped"


def test_max_trades_per_day_halt() -> None:
    lim = RiskLimits(max_trades_per_day=2, max_position_size=10_000)
    rm = RiskManager(limits=lim)
    o = OrderEvent(
        timestamp=_ts(),
        symbol="A",
        order_type=OrderType.MARKET,
        side=OrderSide.BUY,
        quantity=1,
    )
    assert _review(rm, o).action == RiskAction.APPROVE
    assert _review(rm, o).action == RiskAction.APPROVE
    r3 = _review(rm, o)
    assert r3.action == RiskAction.REJECT
    assert r3.reason == "max_trades_per_day"


def test_forced_square_off_rejects_new_risk_allows_flatten() -> None:
    lim = RiskLimits()
    rm = RiskManager(limits=lim)
    late = _ts(15, 21)
    buy = OrderEvent(
        timestamp=late,
        symbol="Z",
        order_type=OrderType.MARKET,
        side=OrderSide.BUY,
        quantity=10,
    )
    r_open = _review(rm, buy, ts=late, positions={})
    assert r_open.rejected
    assert r_open.reason == "square_off_window"

    pos = {"Z": Position(symbol="Z", quantity=10, avg_price=200.0, last_price=200.0)}
    sell = OrderEvent(
        timestamp=late,
        symbol="Z",
        order_type=OrderType.MARKET,
        side=OrderSide.SELL,
        quantity=10,
    )
    r_close = _review(rm, sell, ts=late, positions=pos, ref=200.0)
    assert r_close.action == RiskAction.APPROVE
    assert r_close.allows_execution


def test_square_off_before_cutoff_allows_new_long() -> None:
    lim = RiskLimits()
    rm = RiskManager(limits=lim)
    early = _ts(10, 0)
    buy = OrderEvent(
        timestamp=early,
        symbol="Z",
        order_type=OrderType.MARKET,
        side=OrderSide.BUY,
        quantity=5,
    )
    r = _review(rm, buy, ts=early, positions={})
    assert r.action == RiskAction.APPROVE


def test_max_drawdown_permanent_halt() -> None:
    lim = RiskLimits(max_total_drawdown_pct=0.20)
    rm = RiskManager(limits=lim)
    assert rm.check_circuit_breakers(
        equity=70_000.0,
        peak_equity=100_000.0,
        day_start_equity=100_000.0,
    )
    assert rm.permanent_halt
    assert rm.tripped


def test_modify_clips_to_capital_and_position() -> None:
    lim = RiskLimits(max_position_size=50, max_capital_per_trade=2000.0)
    rm = RiskManager(limits=lim)
    order = OrderEvent(
        timestamp=_ts(),
        symbol="P",
        order_type=OrderType.MARKET,
        side=OrderSide.BUY,
        quantity=100,
    )
    r = _review(rm, order, positions={}, ref=100.0)
    assert r.action == RiskAction.MODIFY
    assert r.order is not None
    assert r.order.quantity == 20


def test_cooldown_after_consecutive_losses_blocks_new_risk() -> None:
    lim = RiskLimits(
        consecutive_losses_for_cooldown=2,
        cooldown_after_losses=timedelta(hours=1),
        max_position_size=1000,
    )
    rm = RiskManager(limits=lim)
    t0 = _ts(11, 0)
    rm.record_fill(t0, -50.0)
    rm.record_fill(t0, -30.0)

    buy = OrderEvent(
        timestamp=t0,
        symbol="Q",
        order_type=OrderType.MARKET,
        side=OrderSide.BUY,
        quantity=5,
    )
    r = _review(rm, buy, ts=t0, positions={})
    assert r.rejected
    assert r.reason == "cooldown"

    pos = {"Q": Position(symbol="Q", quantity=5, avg_price=10.0)}
    sell = OrderEvent(
        timestamp=t0,
        symbol="Q",
        order_type=OrderType.MARKET,
        side=OrderSide.SELL,
        quantity=2,
    )
    r2 = _review(rm, sell, ts=t0, positions=pos, ref=10.0)
    assert r2.allows_execution


def test_naive_timestamp_treated_as_ist_for_square_off() -> None:
    rm = RiskManager(limits=RiskLimits())
    naive_late = datetime(2025, 6, 10, 15, 25, 0)
    buy = OrderEvent(
        timestamp=naive_late,
        symbol="N",
        order_type=OrderType.MARKET,
        side=OrderSide.BUY,
        quantity=1,
    )
    r = rm.review_order(
        buy,
        timestamp=naive_late,
        equity=1_000_000.0,
        peak_equity=1_000_000.0,
        day_start_equity=1_000_000.0,
        positions={},
        reference_price=50.0,
    )
    assert r.reason == "square_off_window"
