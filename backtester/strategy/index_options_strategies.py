"""Example index-option structures (short straddle / strangle / iron condor) on model mids.

These strategies listen to **underlying index** :class:`~backtester.core.events.MarketEvent`
bars and maintain an :class:`~backtester.options.multi_leg.OptionMultiLegBook`. They do not
emit equity :class:`~backtester.core.events.SignalEvent`; instead
:class:`~backtester.core.engine.BacktestEngine` folds :meth:`OptionMultiLegBook.total_index_points`
into :class:`~backtester.portfolio.manager.PortfolioManager` via
:meth:`~backtester.portfolio.manager.PortfolioManager.set_options_overlay` so equity curves and
:class:`~backtester.analytics.performance.PerformanceReport` include mark-to-model options PnL.
"""

from __future__ import annotations

import logging
from collections.abc import Iterable
from datetime import date

from backtester.core.events import FillEvent, MarketEvent, SignalEvent
from backtester.options.contract import OptionContract, OptionRight, lot_size_for_index
from backtester.options.multi_leg import OptionMultiLegBook, OptionStrategyLeg
from backtester.strategy.base import BaseStrategy

logger = logging.getLogger(__name__)

__all__ = [
    "BankniftyShortStrangleStrategy",
    "NiftyIronCondorStrategy",
    "NiftyShortStraddleStrategy",
    "round_strike",
]


def round_strike(spot: float, step: float) -> float:
    return float(round(spot / step) * step)


class NiftyShortStraddleStrategy(BaseStrategy):
    """Short ATM CE + PE with per-leg stop / target in premium **points** (index units)."""

    strategy_id = "NiftyShortStraddle"

    def __init__(
        self,
        *,
        expiry: date,
        underlying: str = "NIFTY",
        implied_vol: float = 0.18,
        risk_free: float = 0.07,
        dividend_yield: float = 0.0,
        strike_step: float = 50.0,
        lots: int = 1,
        stop_loss_call_points: float | None = 80.0,
        stop_loss_put_points: float | None = 80.0,
        target_call_points: float | None = 40.0,
        target_put_points: float | None = 40.0,
    ) -> None:
        self._underlying = underlying.strip().upper()
        self._expiry = expiry
        self._iv = float(implied_vol)
        self._r = float(risk_free)
        self._q = float(dividend_yield)
        self._step = float(strike_step)
        self._lots = int(lots)
        self._sl_c = stop_loss_call_points
        self._sl_p = stop_loss_put_points
        self._tg_c = target_call_points
        self._tg_p = target_put_points
        self.book: OptionMultiLegBook | None = None
        self._opened = False
        self._pending: list[SignalEvent] = []

    def on_market_event(self, event: MarketEvent) -> None:
        self._pending.clear()
        if event.symbol.upper() != self._underlying:
            return
        spot = float(event.close)
        if not self._opened:
            k = round_strike(spot, self._step)
            lot = lot_size_for_index(self._underlying)
            ce = OptionContract(self._underlying, self._expiry, k, OptionRight.CE, lot)
            pe = OptionContract(self._underlying, self._expiry, k, OptionRight.PE, lot)
            legs = [
                OptionStrategyLeg(
                    ce,
                    self._lots,
                    True,
                    None,
                    self._sl_c,
                    self._tg_c,
                ),
                OptionStrategyLeg(
                    pe,
                    self._lots,
                    True,
                    None,
                    self._sl_p,
                    self._tg_p,
                ),
            ]
            self.book = OptionMultiLegBook.from_fixed_iv(
                legs, iv=self._iv, risk_free=self._r, dividend_yield=self._q
            )
            self._opened = True
        assert self.book is not None
        evs = self.book.step(spot=spot, as_of=event.timestamp, expiry_date=self._expiry)
        for e in evs:
            logger.info("%s | %s", self.strategy_id, e)

    def generate_signal(self) -> Iterable[SignalEvent]:
        return tuple(self._pending)

    def on_fill(self, fill_event: FillEvent) -> None:
        return

    def reset(self) -> None:
        self.book = None
        self._opened = False
        self._pending.clear()


class BankniftyShortStrangleStrategy(BaseStrategy):
    """Short OTM call + OTM put (different strikes)."""

    strategy_id = "BankniftyShortStrangle"

    def __init__(
        self,
        *,
        expiry: date,
        underlying: str = "BANKNIFTY",
        implied_vol: float = 0.22,
        risk_free: float = 0.07,
        dividend_yield: float = 0.0,
        strike_step: float = 100.0,
        call_otm_points: float = 500.0,
        put_otm_points: float = 500.0,
        lots: int = 1,
        stop_loss_call_points: float | None = 120.0,
        stop_loss_put_points: float | None = 120.0,
        target_call_points: float | None = 60.0,
        target_put_points: float | None = 60.0,
    ) -> None:
        self._underlying = underlying.strip().upper()
        self._expiry = expiry
        self._iv = float(implied_vol)
        self._r = float(risk_free)
        self._q = float(dividend_yield)
        self._step = float(strike_step)
        self._call_otm = float(call_otm_points)
        self._put_otm = float(put_otm_points)
        self._lots = int(lots)
        self._sl_c = stop_loss_call_points
        self._sl_p = stop_loss_put_points
        self._tg_c = target_call_points
        self._tg_p = target_put_points
        self.book: OptionMultiLegBook | None = None
        self._opened = False
        self._pending: list[SignalEvent] = []

    def on_market_event(self, event: MarketEvent) -> None:
        self._pending.clear()
        if event.symbol.upper() != self._underlying:
            return
        spot = float(event.close)
        if not self._opened:
            kc = round_strike(spot + self._call_otm, self._step)
            kp = round_strike(spot - self._put_otm, self._step)
            lot = lot_size_for_index(self._underlying)
            ce = OptionContract(self._underlying, self._expiry, kc, OptionRight.CE, lot)
            pe = OptionContract(self._underlying, self._expiry, kp, OptionRight.PE, lot)
            legs = [
                OptionStrategyLeg(ce, self._lots, True, None, self._sl_c, self._tg_c),
                OptionStrategyLeg(pe, self._lots, True, None, self._sl_p, self._tg_p),
            ]
            self.book = OptionMultiLegBook.from_fixed_iv(
                legs, iv=self._iv, risk_free=self._r, dividend_yield=self._q
            )
            self._opened = True
        assert self.book is not None
        for e in self.book.step(spot=spot, as_of=event.timestamp, expiry_date=self._expiry):
            logger.info("%s | %s", self.strategy_id, e)

    def generate_signal(self) -> Iterable[SignalEvent]:
        return tuple(self._pending)

    def on_fill(self, fill_event: FillEvent) -> None:
        return

    def reset(self) -> None:
        self.book = None
        self._opened = False
        self._pending.clear()


class NiftyIronCondorStrategy(BaseStrategy):
    """Short OTM call / put, long wider wings (four legs)."""

    strategy_id = "NiftyIronCondor"

    def __init__(
        self,
        *,
        expiry: date,
        underlying: str = "NIFTY",
        implied_vol: float = 0.16,
        risk_free: float = 0.07,
        dividend_yield: float = 0.0,
        strike_step: float = 50.0,
        short_wing: float = 200.0,
        long_wing: float = 400.0,
        lots: int = 1,
        stop_short_call: float | None = 60.0,
        stop_short_put: float | None = 60.0,
        target_short_call: float | None = 25.0,
        target_short_put: float | None = 25.0,
    ) -> None:
        self._underlying = underlying.strip().upper()
        self._expiry = expiry
        self._iv = float(implied_vol)
        self._r = float(risk_free)
        self._q = float(dividend_yield)
        self._step = float(strike_step)
        self._sw = float(short_wing)
        self._lw = float(long_wing)
        self._lots = int(lots)
        self._ssc = stop_short_call
        self._ssp = stop_short_put
        self._tsc = target_short_call
        self._tsp = target_short_put
        self.book: OptionMultiLegBook | None = None
        self._opened = False
        self._pending: list[SignalEvent] = []

    def on_market_event(self, event: MarketEvent) -> None:
        self._pending.clear()
        if event.symbol.upper() != self._underlying:
            return
        spot = float(event.close)
        if not self._opened:
            k0 = round_strike(spot, self._step)
            lot = lot_size_for_index(self._underlying)
            sc = round_strike(k0 + self._sw, self._step)
            lc = round_strike(k0 + self._lw, self._step)
            sp = round_strike(k0 - self._sw, self._step)
            lp = round_strike(k0 - self._lw, self._step)
            legs = [
                OptionStrategyLeg(
                    OptionContract(self._underlying, self._expiry, sc, OptionRight.CE, lot),
                    self._lots,
                    True,
                    None,
                    self._ssc,
                    self._tsc,
                ),
                OptionStrategyLeg(
                    OptionContract(self._underlying, self._expiry, lc, OptionRight.CE, lot),
                    self._lots,
                    False,
                    None,
                    None,
                    None,
                ),
                OptionStrategyLeg(
                    OptionContract(self._underlying, self._expiry, sp, OptionRight.PE, lot),
                    self._lots,
                    True,
                    None,
                    self._ssp,
                    self._tsp,
                ),
                OptionStrategyLeg(
                    OptionContract(self._underlying, self._expiry, lp, OptionRight.PE, lot),
                    self._lots,
                    False,
                    None,
                    None,
                    None,
                ),
            ]
            self.book = OptionMultiLegBook.from_fixed_iv(
                legs, iv=self._iv, risk_free=self._r, dividend_yield=self._q
            )
            self._opened = True
        assert self.book is not None
        for e in self.book.step(spot=spot, as_of=event.timestamp, expiry_date=self._expiry):
            logger.info("%s | %s", self.strategy_id, e)

    def generate_signal(self) -> Iterable[SignalEvent]:
        return tuple(self._pending)

    def on_fill(self, fill_event: FillEvent) -> None:
        return

    def reset(self) -> None:
        self.book = None
        self._opened = False
        self._pending.clear()
