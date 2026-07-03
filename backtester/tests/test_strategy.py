"""Tests for the strategy package: BaseStrategy interface and SMA crossover."""

from __future__ import annotations

import inspect
from abc import ABC
from datetime import datetime
from zoneinfo import ZoneInfo

import pytest

from backtester.core.events import FillEvent, MarketEvent, SignalEvent
from backtester.core.order_types import OrderSide
from backtester.strategy.base import BaseStrategy, Strategy
from backtester.strategy.examples import (
    BuyAndHoldStrategy,
    MovingAverageCrossStrategy,
    SMACrossoverStrategy,
)

IST = ZoneInfo("Asia/Kolkata")


def _bar(
    ts: datetime,
    symbol: str,
    close: float,
    *,
    o: float | None = None,
    h: float | None = None,
    low: float | None = None,
    v: float = 1_000_000.0,
) -> MarketEvent:
    o = o if o is not None else close
    h = h if h is not None else close
    low_val = low if low is not None else close
    return MarketEvent(
        timestamp=ts,
        symbol=symbol,
        open=o,
        high=h,
        low=low_val,
        close=close,
        volume=v,
    )


# ---------------------------------------------------------------------------
# BaseStrategy interface
# ---------------------------------------------------------------------------


class TestBaseStrategyInterface:
    def test_base_strategy_is_abstract(self) -> None:
        assert inspect.isabstract(BaseStrategy)
        assert issubclass(BaseStrategy, ABC)

    def test_strategy_is_alias_for_base_strategy(self) -> None:
        assert Strategy is BaseStrategy

    def test_cannot_instantiate_base_strategy(self) -> None:
        with pytest.raises(TypeError):
            BaseStrategy()  # type: ignore[abstract]

    def test_required_abstract_methods_exist(self) -> None:
        assert "on_market_event" in BaseStrategy.__abstractmethods__
        assert "generate_signal" in BaseStrategy.__abstractmethods__

    def test_optional_hooks_not_abstract(self) -> None:
        assert "on_fill" not in BaseStrategy.__abstractmethods__
        assert "reset" not in BaseStrategy.__abstractmethods__

    def test_sma_subclasses_base_strategy(self) -> None:
        s = SMACrossoverStrategy(["X"], fast_window=2, slow_window=5, quantity=10)
        assert isinstance(s, BaseStrategy)

    def test_reset_clears_sma_state(self) -> None:
        s = SMACrossoverStrategy(["INFY"], fast_window=2, slow_window=4, quantity=1)
        t0 = datetime(2024, 1, 2, 9, 15, tzinfo=IST)
        for px in [100.0, 100.0, 100.0, 100.0, 110.0]:
            s.on_market_event(_bar(t0, "INFY", px))
            list(s.generate_signal())
        s.reset()
        for px in [100.0, 100.0, 100.0, 100.0, 110.0]:
            s.on_market_event(_bar(t0, "INFY", px))
        sigs = list(s.generate_signal())
        assert len(sigs) == 1
        assert sigs[0].direction == "LONG"


# ---------------------------------------------------------------------------
# SMA signal generation
# ---------------------------------------------------------------------------


class TestSMASignalGeneration:
    def test_bullish_cross_emits_long(self) -> None:
        """After enough flat bars, a jump in close triggers fast SMA above slow."""
        s = SMACrossoverStrategy(["INFY"], fast_window=2, slow_window=5, quantity=7)
        t0 = datetime(2024, 1, 2, 9, 15, tzinfo=IST)
        for px in [100.0, 100.0, 100.0, 100.0, 100.0]:
            s.on_market_event(_bar(t0, "INFY", px))
            assert list(s.generate_signal()) == []
        s.on_market_event(_bar(t0, "INFY", 106.0))
        sigs = list(s.generate_signal())
        assert len(sigs) == 1
        assert sigs[0].direction == "LONG"
        assert sigs[0].symbol == "INFY"
        assert sigs[0].quantity == 7
        assert sigs[0].strategy_id == "SMACrossover"

    def test_bearish_cross_emits_exit_after_long_fill(self) -> None:
        s = SMACrossoverStrategy(["INFY"], fast_window=2, slow_window=3, quantity=5)
        t0 = datetime(2024, 1, 2, 9, 15, tzinfo=IST)
        prices = [100.0, 100.0, 100.0, 120.0]
        for px in prices:
            s.on_market_event(_bar(t0, "INFY", px))
            list(s.generate_signal())
        s.on_fill(
            FillEvent(
                timestamp=t0,
                symbol="INFY",
                side=OrderSide.BUY,
                quantity=5,
                fill_price=118.0,
            )
        )
        exits: list[SignalEvent] = []
        for px in [118.0, 117.0, 80.0]:
            s.on_market_event(_bar(t0, "INFY", px))
            exits.extend(sig for sig in s.generate_signal() if sig.direction == "EXIT")
        assert len(exits) == 1
        assert exits[0].quantity == 5

    def test_ignores_symbols_not_in_universe(self) -> None:
        s = SMACrossoverStrategy(["INFY"], fast_window=2, slow_window=3, quantity=1)
        t0 = datetime(2024, 1, 2, 9, 15, tzinfo=IST)
        for _ in range(10):
            s.on_market_event(_bar(t0, "OTHER", 50.0))
            assert list(s.generate_signal()) == []

    def test_moving_average_cross_alias_parameters(self) -> None:
        s = MovingAverageCrossStrategy(["INFY"], fast=2, slow=5, quantity=3)
        assert s.fast == 2
        assert s.slow == 5


# ---------------------------------------------------------------------------
# No duplicate LONG while in position
# ---------------------------------------------------------------------------


class TestNoDuplicateLongInPosition:
    def test_no_second_long_while_flat_but_fill_established_long(self) -> None:
        """After BUY fill, many bars with fast > slow do not emit another LONG."""
        s = SMACrossoverStrategy(["INFY"], fast_window=2, slow_window=4, quantity=10)
        t0 = datetime(2024, 1, 2, 9, 15, tzinfo=IST)
        seq = [100.0, 100.0, 100.0, 100.0, 120.0, 121.0, 122.0, 123.0]
        longs = 0
        for px in seq:
            s.on_market_event(_bar(t0, "INFY", px))
            for sig in s.generate_signal():
                if sig.direction == "LONG":
                    longs += 1
        assert longs == 1
        s.on_fill(
            FillEvent(
                timestamp=t0, symbol="INFY", side=OrderSide.BUY, quantity=10, fill_price=120.0
            )
        )
        for px in [124.0, 125.0, 126.0, 127.0]:
            s.on_market_event(_bar(t0, "INFY", px))
            for sig in s.generate_signal():
                assert sig.direction != "LONG"

    def test_second_long_after_exit_fill(self) -> None:
        """After SELL fill (flat), a new bullish cross can LONG again."""
        s = SMACrossoverStrategy(["INFY"], fast_window=2, slow_window=3, quantity=2)
        t0 = datetime(2024, 1, 2, 9, 15, tzinfo=IST)
        for px in [100.0, 100.0, 100.0, 130.0]:
            s.on_market_event(_bar(t0, "INFY", px))
            list(s.generate_signal())
        s.on_fill(
            FillEvent(timestamp=t0, symbol="INFY", side=OrderSide.BUY, quantity=2, fill_price=128.0)
        )
        for px in [128.0, 127.0, 90.0]:
            s.on_market_event(_bar(t0, "INFY", px))
            list(s.generate_signal())
        s.on_fill(
            FillEvent(timestamp=t0, symbol="INFY", side=OrderSide.SELL, quantity=2, fill_price=91.0)
        )
        for px in [90.0, 90.0, 90.0, 120.0]:
            s.on_market_event(_bar(t0, "INFY", px))
        sigs = [x for x in s.generate_signal() if x.direction == "LONG"]
        assert len(sigs) == 1


# ---------------------------------------------------------------------------
# Buy-and-hold + construction (legacy)
# ---------------------------------------------------------------------------


class TestBuyAndHoldAndConstruction:
    def test_buy_and_hold_construct(self) -> None:
        s = BuyAndHoldStrategy(symbols=["RELIANCE", "TCS"])
        assert s.symbols == ("RELIANCE", "TCS")
        assert s.strategy_id == "BuyAndHold"

    def test_ma_cross_validates_windows(self) -> None:
        with pytest.raises(ValueError):
            MovingAverageCrossStrategy(symbols=["INFY"], fast=50, slow=50)
        with pytest.raises(ValueError):
            MovingAverageCrossStrategy(symbols=["INFY"], fast=100, slow=20)

    def test_sma_invalid_quantity(self) -> None:
        with pytest.raises(ValueError):
            SMACrossoverStrategy(["X"], fast_window=2, slow_window=5, quantity=0)
