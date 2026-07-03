"""Example strategies built on :class:`~backtester.strategy.base.BaseStrategy`."""

from __future__ import annotations

from collections.abc import Iterable

from backtester.core.events import FillEvent, MarketEvent, SignalEvent
from backtester.core.order_types import OrderSide
from backtester.strategy.base import BaseStrategy

__all__ = ["BuyAndHoldStrategy", "MovingAverageCrossStrategy", "SMACrossoverStrategy"]


class BuyAndHoldStrategy(BaseStrategy):
    """Emit a single ``LONG`` signal per symbol on the first bar seen for that symbol."""

    strategy_id = "BuyAndHold"

    def __init__(
        self,
        symbols: Iterable[str],
        *,
        quantity: int | None = 1,
    ) -> None:
        self.symbols: tuple[str, ...] = tuple(s.strip().upper() for s in symbols if s.strip())
        self._quantity = quantity
        self._pending: list[SignalEvent] = []
        self._issued: set[str] = set()

    def on_market_event(self, event: MarketEvent) -> None:
        sym = event.symbol.upper()
        if sym not in self.symbols:
            return
        if sym in self._issued:
            return
        self._pending.append(
            SignalEvent(
                timestamp=event.timestamp,
                strategy_id=self.strategy_id,
                symbol=sym,
                direction="LONG",
                strength=1.0,
                quantity=self._quantity,
            )
        )
        self._issued.add(sym)

    def generate_signal(self) -> Iterable[SignalEvent]:
        out = tuple(self._pending)
        self._pending.clear()
        return out

    def reset(self) -> None:
        self._pending.clear()
        self._issued.clear()


class SMACrossoverStrategy(BaseStrategy):
    """Simple moving-average crossover on closing prices.

    * **Buy** when the fast SMA crosses *above* the slow SMA (bullish crossover).
    * **Sell / exit** when the fast SMA crosses *below* the slow SMA (bearish
      crossover).

    Emits :class:`SignalEvent` with ``direction`` ``LONG`` or ``EXIT`` and the
    configured ``quantity``. While already long, no additional ``LONG`` signals
    are emitted; while flat, no ``EXIT`` signals are emitted. Position state is
    updated from :meth:`on_fill` so it stays aligned with the execution layer.
    """

    strategy_id = "SMACrossover"

    def __init__(
        self,
        symbols: Iterable[str],
        *,
        fast_window: int,
        slow_window: int,
        quantity: int = 1,
    ) -> None:
        if fast_window < 1 or slow_window < 1:
            raise ValueError("fast_window and slow_window must be >= 1")
        if fast_window >= slow_window:
            raise ValueError(
                f"fast_window ({fast_window}) must be less than slow_window ({slow_window})"
            )
        if quantity < 1:
            raise ValueError(f"quantity must be >= 1, got {quantity}")

        self.symbols: frozenset[str] = frozenset(
            s.strip().upper() for s in symbols if s and s.strip()
        )
        self.fast_window = fast_window
        self.slow_window = slow_window
        self.quantity = quantity

        self._closes: dict[str, list[float]] = {s: [] for s in self.symbols}
        self._in_position: dict[str, bool] = dict.fromkeys(self.symbols, False)
        self._pending: list[SignalEvent] = []

    def on_market_event(self, event: MarketEvent) -> None:
        sym = event.symbol.upper()
        if sym not in self.symbols:
            return

        closes = self._closes.setdefault(sym, [])
        close = float(event.close)
        closes.append(close)

        n = len(closes)
        if n < self.slow_window + 1:
            return

        prev = closes[:-1]
        fast_prev = _sma_last(prev, self.fast_window)
        slow_prev = _sma_last(prev, self.slow_window)
        fast_curr = _sma_last(closes, self.fast_window)
        slow_curr = _sma_last(closes, self.slow_window)

        bull_cross = fast_prev <= slow_prev and fast_curr > slow_curr
        bear_cross = fast_prev >= slow_prev and fast_curr < slow_curr

        if bull_cross and not self._in_position[sym]:
            self._pending.append(
                SignalEvent(
                    timestamp=event.timestamp,
                    strategy_id=self.strategy_id,
                    symbol=sym,
                    direction="LONG",
                    strength=1.0,
                    quantity=self.quantity,
                )
            )
        elif bear_cross and self._in_position[sym]:
            self._pending.append(
                SignalEvent(
                    timestamp=event.timestamp,
                    strategy_id=self.strategy_id,
                    symbol=sym,
                    direction="EXIT",
                    strength=1.0,
                    quantity=self.quantity,
                )
            )

    def generate_signal(self) -> Iterable[SignalEvent]:
        out = tuple(self._pending)
        self._pending.clear()
        return out

    def on_fill(self, fill_event: FillEvent) -> None:
        sym = fill_event.symbol.upper()
        if sym not in self.symbols:
            return
        if fill_event.side == OrderSide.BUY and fill_event.quantity > 0:
            self._in_position[sym] = True
        elif fill_event.side == OrderSide.SELL and fill_event.quantity > 0:
            self._in_position[sym] = False

    def reset(self) -> None:
        self._closes = {s: [] for s in self.symbols}
        self._in_position = dict.fromkeys(self.symbols, False)
        self._pending.clear()


class MovingAverageCrossStrategy(SMACrossoverStrategy):
    """Backwards-compatible name; ``fast`` / ``slow`` map to SMA windows."""

    strategy_id = "MovingAverageCross"

    def __init__(
        self,
        symbols: Iterable[str],
        *,
        fast: int = 20,
        slow: int = 50,
        quantity: int = 1,
    ) -> None:
        super().__init__(symbols, fast_window=fast, slow_window=slow, quantity=quantity)

    @property
    def fast(self) -> int:
        return self.fast_window

    @property
    def slow(self) -> int:
        return self.slow_window


def _sma_last(values: list[float], window: int) -> float:
    """Simple moving average over the last ``window`` closes."""
    if len(values) < window:
        raise ValueError("not enough values for SMA")
    return sum(values[-window:]) / float(window)
