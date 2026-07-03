"""Multi-factor momentum strategy with trend regime filter and ATR trailing stop.

:class:`MomentumRSIStrategy` improves on a plain moving-average crossover by
combining four independent, well-understood signals so that trades are only
taken when trend, momentum, and regime agree, and are exited on a volatility
-aware stop rather than waiting for a slow crossover:

1. **Trend** — an exponential moving-average (EMA) crossover (fast over slow).
   EMAs react faster than SMAs, reducing crossover lag.
2. **Regime filter** — only go long when price trades above a long "trend" EMA,
   so the strategy stays flat during sustained downtrends.
3. **Momentum filter (RSI)** — skip entries when Wilder's RSI is already
   overbought (avoid chasing), and force an exit when RSI becomes extreme.
4. **Risk exit (ATR trailing stop)** — after entry, trail a stop at
   ``highest_close_since_entry - atr_stop_mult * ATR``. This caps downside and
   locks in gains independently of the crossover.

The implementation is pure Python and free of unseeded randomness/I-O so
backtests stay reproducible, matching the conventions of the example
strategies. Indicators are recomputed per bar for clarity; histories here are
small (daily bars), so the O(n) recompute cost is negligible.
"""

from __future__ import annotations

from collections.abc import Iterable

from backtester.core.events import FillEvent, MarketEvent, SignalEvent
from backtester.core.order_types import OrderSide
from backtester.strategy.base import BaseStrategy

__all__ = ["MomentumRSIStrategy"]


class MomentumRSIStrategy(BaseStrategy):
    """EMA trend + RSI momentum + regime filter + ATR trailing-stop strategy.

    Entry (when flat), all must hold on the same bar:
      * bullish EMA crossover (fast crosses above slow),
      * close is above the long-term trend EMA (uptrend regime), and
      * RSI is below ``rsi_overbought`` (momentum present but not overheated).

    Exit (when long), any triggers:
      * bearish EMA crossover (fast crosses below slow),
      * RSI rises above ``rsi_exit`` (blow-off / mean-reversion risk), or
      * close falls to/through the ATR trailing stop.
    """

    strategy_id = "MomentumRSI"

    def __init__(
        self,
        symbols: Iterable[str],
        *,
        fast_window: int = 12,
        slow_window: int = 26,
        trend_window: int = 50,
        rsi_window: int = 14,
        rsi_overbought: float = 70.0,
        rsi_exit: float = 78.0,
        atr_window: int = 14,
        atr_stop_mult: float = 3.0,
        quantity: int = 1,
    ) -> None:
        if fast_window < 1 or slow_window < 1 or trend_window < 1:
            raise ValueError("EMA windows must be >= 1")
        if fast_window >= slow_window:
            raise ValueError(
                f"fast_window ({fast_window}) must be less than slow_window ({slow_window})"
            )
        if rsi_window < 2 or atr_window < 1:
            raise ValueError("rsi_window must be >= 2 and atr_window >= 1")
        if not 0.0 < rsi_overbought <= 100.0 or not 0.0 < rsi_exit <= 100.0:
            raise ValueError("RSI thresholds must be in (0, 100]")
        if atr_stop_mult <= 0.0:
            raise ValueError("atr_stop_mult must be > 0")
        if quantity < 1:
            raise ValueError(f"quantity must be >= 1, got {quantity}")

        self.symbols: frozenset[str] = frozenset(
            s.strip().upper() for s in symbols if s and s.strip()
        )
        self.fast_window = fast_window
        self.slow_window = slow_window
        self.trend_window = trend_window
        self.rsi_window = rsi_window
        self.rsi_overbought = rsi_overbought
        self.rsi_exit = rsi_exit
        self.atr_window = atr_window
        self.atr_stop_mult = atr_stop_mult
        self.quantity = quantity

        # Minimum bars needed before any indicator/crossover is well-defined.
        self._min_bars = (
            max(slow_window, trend_window, rsi_window + 1, atr_window + 1) + 1
        )

        self._closes: dict[str, list[float]] = {s: [] for s in self.symbols}
        self._highs: dict[str, list[float]] = {s: [] for s in self.symbols}
        self._lows: dict[str, list[float]] = {s: [] for s in self.symbols}
        self._in_position: dict[str, bool] = dict.fromkeys(self.symbols, False)
        self._peak_close: dict[str, float] = dict.fromkeys(self.symbols, 0.0)
        self._pending: list[SignalEvent] = []

    def on_market_event(self, event: MarketEvent) -> None:
        sym = event.symbol.upper()
        if sym not in self.symbols:
            return

        closes = self._closes[sym]
        highs = self._highs[sym]
        lows = self._lows[sym]
        close = float(event.close)
        closes.append(close)
        highs.append(float(event.high))
        lows.append(float(event.low))

        if len(closes) < self._min_bars:
            return

        fast_prev = _ema_last(closes[:-1], self.fast_window)
        slow_prev = _ema_last(closes[:-1], self.slow_window)
        fast_curr = _ema_last(closes, self.fast_window)
        slow_curr = _ema_last(closes, self.slow_window)
        trend_curr = _ema_last(closes, self.trend_window)
        rsi_curr = _rsi_last(closes, self.rsi_window)
        atr_curr = _atr_last(highs, lows, closes, self.atr_window)

        bull_cross = fast_prev <= slow_prev and fast_curr > slow_curr
        bear_cross = fast_prev >= slow_prev and fast_curr < slow_curr

        if not self._in_position[sym]:
            uptrend = close > trend_curr
            not_overbought = rsi_curr < self.rsi_overbought
            if bull_cross and uptrend and not_overbought:
                self._peak_close[sym] = close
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
            return

        # In position: update trailing peak, then test all exit conditions.
        if close > self._peak_close[sym]:
            self._peak_close[sym] = close
        trailing_stop = self._peak_close[sym] - self.atr_stop_mult * atr_curr

        stop_hit = close <= trailing_stop
        rsi_extreme = rsi_curr > self.rsi_exit
        if bear_cross or rsi_extreme or stop_hit:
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
            self._peak_close[sym] = max(self._peak_close[sym], float(fill_event.fill_price))
        elif fill_event.side == OrderSide.SELL and fill_event.quantity > 0:
            self._in_position[sym] = False
            self._peak_close[sym] = 0.0

    def reset(self) -> None:
        self._closes = {s: [] for s in self.symbols}
        self._highs = {s: [] for s in self.symbols}
        self._lows = {s: [] for s in self.symbols}
        self._in_position = dict.fromkeys(self.symbols, False)
        self._peak_close = dict.fromkeys(self.symbols, 0.0)
        self._pending.clear()


def _ema_last(values: list[float], window: int) -> float:
    """Exponential moving average of the last bars, seeded with an SMA."""
    if len(values) < window:
        raise ValueError("not enough values for EMA")
    alpha = 2.0 / (window + 1.0)
    ema = sum(values[:window]) / float(window)
    for value in values[window:]:
        ema = alpha * value + (1.0 - alpha) * ema
    return ema


def _rsi_last(closes: list[float], window: int) -> float:
    """Wilder's Relative Strength Index over the most recent bars (0..100)."""
    if len(closes) < window + 1:
        raise ValueError("not enough values for RSI")
    gains = 0.0
    losses = 0.0
    for i in range(1, window + 1):
        delta = closes[i] - closes[i - 1]
        if delta >= 0.0:
            gains += delta
        else:
            losses -= delta
    avg_gain = gains / window
    avg_loss = losses / window
    for i in range(window + 1, len(closes)):
        delta = closes[i] - closes[i - 1]
        gain = delta if delta > 0.0 else 0.0
        loss = -delta if delta < 0.0 else 0.0
        avg_gain = (avg_gain * (window - 1) + gain) / window
        avg_loss = (avg_loss * (window - 1) + loss) / window
    if avg_loss == 0.0:
        return 100.0
    rs = avg_gain / avg_loss
    return 100.0 - 100.0 / (1.0 + rs)


def _atr_last(
    highs: list[float], lows: list[float], closes: list[float], window: int
) -> float:
    """Wilder's Average True Range over the most recent bars."""
    n = len(closes)
    if n < window + 1:
        raise ValueError("not enough values for ATR")
    true_ranges: list[float] = []
    for i in range(1, n):
        high_low = highs[i] - lows[i]
        high_close = abs(highs[i] - closes[i - 1])
        low_close = abs(lows[i] - closes[i - 1])
        true_ranges.append(max(high_low, high_close, low_close))
    atr = sum(true_ranges[:window]) / float(window)
    for tr in true_ranges[window:]:
        atr = (atr * (window - 1) + tr) / window
    return atr
