"""Multi-leg index option book with per-leg stop-loss and target (premium points)."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import date, datetime, time
from typing import Any

from backtester.options.black_scholes import european_price
from backtester.options.chain import OptionChain
from backtester.options.contract import OptionContract

__all__ = ["OptionMultiLegBook", "OptionStrategyLeg"]


def year_fraction_to_expiry(
    *,
    as_of: datetime,
    expiry_date: date,
    timezone: str = "Asia/Kolkata",
) -> float:
    """Calendar year fraction from ``as_of`` to expiry session close (15:30 IST default)."""
    from zoneinfo import ZoneInfo

    tz = ZoneInfo(timezone)
    ts = as_of.astimezone(tz)
    exp_close = datetime.combine(expiry_date, time(15, 30), tzinfo=tz)
    sec = (exp_close - ts).total_seconds()
    return max(sec / (365.25 * 24 * 3600.0), 1e-8)


@dataclass
class OptionStrategyLeg:
    """One leg with optional per-leg risk parameters (premium **points** per index unit)."""

    contract: OptionContract
    lots: int
    is_short: bool
    entry_premium_per_unit: float | None = None
    stop_loss_adverse_points: float | None = None
    target_favorable_points: float | None = None
    is_open: bool = True

    def premium_mtm_per_unit(self, mark: float) -> float:
        """Mark-to-market in index points per unit (long = mark - entry; short = entry - mark)."""
        if self.entry_premium_per_unit is None:
            return 0.0
        e = float(self.entry_premium_per_unit)
        if self.is_short:
            return e - float(mark)
        return float(mark) - e


@dataclass
class OptionMultiLegBook:
    """Mark-to-model multi-leg book; closes legs on stop / target in premium space."""

    legs: list[OptionStrategyLeg]
    risk_free: float = 0.07
    dividend_yield: float = 0.0
    realized_pnl_index_points: float = 0.0
    _sigma_fn: Callable[[OptionContract, float], float] | None = field(default=None, repr=False)

    @classmethod
    def from_fixed_iv(
        cls, legs: list[OptionStrategyLeg], *, iv: float, **kwargs: Any
    ) -> OptionMultiLegBook:
        book = cls(legs=list(legs), **kwargs)

        def _sig(_c: OptionContract, _T: float) -> float:
            return float(iv)

        book._sigma_fn = _sig
        return book

    @classmethod
    def from_chain(
        cls, legs: list[OptionStrategyLeg], *, chain: OptionChain, default_iv: float
    ) -> OptionMultiLegBook:
        book = cls(legs=list(legs))

        def _sig(c: OptionContract, _T: float) -> float:
            return chain.mid_iv(c.expiry, c.strike, c.right, default=default_iv)

        book._sigma_fn = _sig
        return book

    def _sigma(self, c: OptionContract, T: float) -> float:
        if self._sigma_fn is None:
            raise RuntimeError("sigma provider not configured; use from_fixed_iv or from_chain")
        return float(self._sigma_fn(c, T))

    def mark_leg(self, leg: OptionStrategyLeg, spot: float, T: float) -> float:
        sig = self._sigma(leg.contract, T)
        return european_price(
            spot,
            leg.contract.strike,
            T,
            self.risk_free,
            self.dividend_yield,
            sig,
            leg.contract.right,
        )

    def step(
        self,
        *,
        spot: float,
        as_of: datetime,
        expiry_date: date,
        timezone: str = "Asia/Kolkata",
    ) -> list[str]:
        """Update marks; close legs that hit stop/target. Returns list of human-readable events."""
        T = year_fraction_to_expiry(as_of=as_of, expiry_date=expiry_date, timezone=timezone)
        events: list[str] = []
        for leg in self.legs:
            if not leg.is_open:
                continue
            mark = self.mark_leg(leg, spot, T)
            if leg.entry_premium_per_unit is None:
                leg.entry_premium_per_unit = float(mark)
                continue

            entry = float(leg.entry_premium_per_unit)
            if leg.is_short:
                adverse = float(mark) - entry
                favorable = entry - float(mark)
            else:
                adverse = entry - float(mark)
                favorable = float(mark) - entry

            if leg.stop_loss_adverse_points is not None and adverse >= float(
                leg.stop_loss_adverse_points
            ):
                self._close_leg(leg, spot, T, reason="stop_loss")
                events.append(f"SL {leg.contract.right.value} K={leg.contract.strike}")
            elif leg.target_favorable_points is not None and favorable >= float(
                leg.target_favorable_points
            ):
                self._close_leg(leg, spot, T, reason="target")
                events.append(f"target {leg.contract.right.value} K={leg.contract.strike}")
        return events

    def _close_leg(self, leg: OptionStrategyLeg, spot: float, T: float, *, reason: str) -> None:
        if not leg.is_open or leg.entry_premium_per_unit is None:
            return
        exit_mark = self.mark_leg(leg, spot, T)
        e = float(leg.entry_premium_per_unit)
        pnl_unit = e - float(exit_mark) if leg.is_short else float(exit_mark) - e
        mult = float(leg.contract.lot_size) * int(leg.lots)
        self.realized_pnl_index_points += pnl_unit * mult
        leg.is_open = False
        _ = reason

    def close_all(
        self, spot: float, as_of: datetime, expiry_date: date, *, timezone: str = "Asia/Kolkata"
    ) -> None:
        """Force-close every open leg at model mids."""
        T = year_fraction_to_expiry(as_of=as_of, expiry_date=expiry_date, timezone=timezone)
        for leg in self.legs:
            if leg.is_open:
                self._close_leg(leg, spot, T, reason="manual")

    def unrealized_index_points(
        self, spot: float, as_of: datetime, expiry_date: date, *, timezone: str
    ) -> float:
        T = year_fraction_to_expiry(as_of=as_of, expiry_date=expiry_date, timezone=timezone)
        total = 0.0
        for leg in self.legs:
            if not leg.is_open or leg.entry_premium_per_unit is None:
                continue
            mark = self.mark_leg(leg, spot, T)
            e = float(leg.entry_premium_per_unit)
            pnl_unit = e - float(mark) if leg.is_short else float(mark) - e
            total += pnl_unit * float(leg.contract.lot_size) * int(leg.lots)
        return total

    def total_index_points(
        self, spot: float, as_of: datetime, expiry_date: date, *, timezone: str
    ) -> float:
        return self.realized_pnl_index_points + self.unrealized_index_points(
            spot, as_of, expiry_date, timezone=timezone
        )
