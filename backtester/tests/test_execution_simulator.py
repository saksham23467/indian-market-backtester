"""Execution simulator: market fills, slippage, partials, and rejections."""

from __future__ import annotations

from datetime import datetime
from typing import Any, cast
from zoneinfo import ZoneInfo

import pytest

from backtester.core.events import FillEvent, MarketEvent, SignalEvent
from backtester.core.order_types import OrderSide, OrderStatus, OrderType
from backtester.execution.simulator import ExecutionSimulator
from backtester.execution.slippage import FixedBpsSlippage

IST = ZoneInfo("Asia/Kolkata")


def _bar(
    ts: datetime,
    symbol: str,
    *,
    o: float,
    c: float = 100.0,
    vol: float = 1_000_000.0,
) -> MarketEvent:
    return MarketEvent(
        timestamp=ts,
        symbol=symbol,
        open=o,
        high=max(o, c),
        low=min(o, c),
        close=c,
        volume=vol,
    )


def _sig(
    ts: datetime, symbol: str = "RELIANCE", *, qty: int = 100, direction: str = "LONG"
) -> SignalEvent:
    return SignalEvent(
        timestamp=ts,
        strategy_id="S",
        symbol=symbol,
        direction=direction,  # type: ignore[arg-type]
        quantity=qty,
    )


class TestSignalToOrderEvent:
    def test_long_to_buy_market(self) -> None:
        ts = datetime(2024, 1, 2, 9, 15, tzinfo=IST)
        sim = ExecutionSimulator()
        sig = _sig(ts, "RELIANCE", qty=50)
        ev = sim.signal_to_order_event(sig, timestamp=ts)
        assert ev.order_type is OrderType.MARKET
        assert ev.side is OrderSide.BUY
        assert ev.quantity == 50
        assert ev.symbol == "RELIANCE"

    def test_exit_to_sell(self) -> None:
        ts = datetime(2024, 1, 2, 9, 15, tzinfo=IST)
        sim = ExecutionSimulator()
        sig = SignalEvent(
            timestamp=ts,
            strategy_id="S",
            symbol="INFY",
            direction="EXIT",
            quantity=10,
        )
        ev = sim.signal_to_order_event(sig, timestamp=ts)
        assert ev.side is OrderSide.SELL


class TestMarketOrderFill:
    def test_fills_on_bar_after_enqueue_at_open(self) -> None:
        t0 = datetime(2024, 1, 2, 9, 15, tzinfo=IST)
        t1 = datetime(2024, 1, 2, 9, 30, tzinfo=IST)
        sim = ExecutionSimulator(slippage_bps=0.0, volume_participation=1.0)
        sim.enqueue_from_signal(_sig(t0, "RELIANCE", qty=100), timestamp=t0)
        batch = sim.process_market_bar(_bar(t1, "RELIANCE", o=250.0, vol=500_000.0))
        assert len(batch.fills) == 1
        f = batch.fills[0]
        assert isinstance(f, FillEvent)
        assert f.quantity == 100
        assert f.fill_price == pytest.approx(250.0)
        assert f.side is OrderSide.BUY

    def test_no_fill_same_bar_queue(self) -> None:
        """Order queued from a signal is not filled until a strictly later bar."""
        t0 = datetime(2024, 1, 2, 9, 15, tzinfo=IST)
        sim = ExecutionSimulator(slippage_bps=0.0, volume_participation=1.0)
        sim.enqueue_from_signal(_sig(t0, "RELIANCE", qty=10), timestamp=t0)
        batch = sim.process_market_bar(_bar(t0, "RELIANCE", o=100.0))
        assert batch.fills == []
        assert len(sim.pending_orders) == 1


class TestSlippageCalculation:
    def test_buy_pays_above_open(self) -> None:
        t0 = datetime(2024, 1, 2, 9, 15, tzinfo=IST)
        t1 = datetime(2024, 1, 2, 9, 30, tzinfo=IST)
        sim = ExecutionSimulator(slippage_bps=100.0, volume_participation=1.0)
        sim.enqueue_from_signal(_sig(t0, "RELIANCE", qty=1), timestamp=t0)
        batch = sim.process_market_bar(_bar(t1, "RELIANCE", o=100.0))
        assert batch.fills[0].fill_price == pytest.approx(101.0)

    def test_fixed_bps_slippage_matches_formula(self) -> None:
        from backtester.core.events import OrderEvent

        slip = FixedBpsSlippage(bps=10.0)
        ts = datetime(2024, 1, 1, tzinfo=IST)
        buy = OrderEvent(timestamp=ts, symbol="X", side=OrderSide.BUY, quantity=1)
        sell = OrderEvent(timestamp=ts, symbol="X", side=OrderSide.SELL, quantity=1)
        assert slip.adjust(200.0, buy) == pytest.approx(200.2)
        assert slip.adjust(200.0, sell) == pytest.approx(199.8)


class TestPartialFill:
    def test_respects_volume_participation(self) -> None:
        t0 = datetime(2024, 1, 2, 9, 15, tzinfo=IST)
        t1 = datetime(2024, 1, 2, 9, 30, tzinfo=IST)
        t2 = datetime(2024, 1, 2, 9, 45, tzinfo=IST)
        t3 = datetime(2024, 1, 2, 10, 0, tzinfo=IST)
        sim = ExecutionSimulator(slippage_bps=0.0, volume_participation=0.1)
        sim.enqueue_from_signal(_sig(t0, "RELIANCE", qty=250), timestamp=t0)
        b1 = sim.process_market_bar(_bar(t1, "RELIANCE", o=100.0, vol=1000.0))
        assert len(b1.fills) == 1
        assert b1.fills[0].quantity == 100
        b2 = sim.process_market_bar(_bar(t2, "RELIANCE", o=100.0, vol=1000.0))
        assert len(b2.fills) == 1
        assert b2.fills[0].quantity == 100
        b3 = sim.process_market_bar(_bar(t3, "RELIANCE", o=100.0, vol=1000.0))
        assert b3.fills[0].quantity == 50
        assert sim.pending_orders == ()


class TestRejectedOrder:
    def test_rejects_zero_volume(self) -> None:
        t0 = datetime(2024, 1, 2, 9, 15, tzinfo=IST)
        t1 = datetime(2024, 1, 2, 9, 30, tzinfo=IST)
        sim = ExecutionSimulator(slippage_bps=0.0, volume_participation=0.5)
        sim.enqueue_from_signal(_sig(t0, "RELIANCE", qty=10), timestamp=t0)
        batch = sim.process_market_bar(_bar(t1, "RELIANCE", o=100.0, vol=0.0))
        assert batch.fills == []
        assert len(batch.rejected) == 1
        assert batch.rejected[0].status is OrderStatus.REJECTED

    def test_rejects_invalid_open(self) -> None:
        t0 = datetime(2024, 1, 2, 9, 15, tzinfo=IST)
        t1 = datetime(2024, 1, 2, 9, 30, tzinfo=IST)
        sim = ExecutionSimulator()
        sim.enqueue_from_signal(_sig(t0, "RELIANCE", qty=1), timestamp=t0)
        batch = sim.process_market_bar(_bar(t1, "RELIANCE", o=0.0, vol=1_000_000.0))
        assert batch.fills == []
        assert batch.rejected[0].status is OrderStatus.REJECTED


class TestOrderModel:
    def test_order_status_progression_partial_then_filled(self) -> None:
        t0 = datetime(2024, 1, 2, 9, 15, tzinfo=IST)
        t1 = datetime(2024, 1, 2, 9, 30, tzinfo=IST)
        t2 = datetime(2024, 1, 2, 9, 45, tzinfo=IST)
        sim = ExecutionSimulator(slippage_bps=0.0, volume_participation=0.2)
        o = sim.enqueue_from_signal(_sig(t0, "TCS", qty=100), timestamp=t0)
        assert o.status is OrderStatus.NEW
        sim.process_market_bar(_bar(t1, "TCS", o=50.0, vol=200.0))
        o_mut = cast(Any, o)
        assert o_mut.status is OrderStatus.PARTIALLY_FILLED
        assert o_mut.filled_quantity == 40
        sim.process_market_bar(_bar(t2, "TCS", o=50.0, vol=500.0))
        o_final = cast(Any, o)
        assert o_final.status is OrderStatus.FILLED
        assert o_final.filled_quantity == 100
