"""Multi-leg option book PnL."""

from __future__ import annotations

from datetime import UTC, date, datetime
from pathlib import Path

import pytest

from backtester.options.chain import load_option_chain_csv
from backtester.options.contract import OptionContract, OptionRight, lot_size_for_index
from backtester.options.multi_leg import OptionMultiLegBook, OptionStrategyLeg


def _ts(d: date, h: int = 10) -> datetime:
    return datetime(d.year, d.month, d.day, h, 0, tzinfo=UTC)


def test_multi_leg_short_straddle_stops(tmp_path: Path) -> None:
    exp = date(2026, 12, 31)
    lot = lot_size_for_index("NIFTY")
    k = 25000.0
    ce = OptionContract("NIFTY", exp, k, OptionRight.CE, lot)
    pe = OptionContract("NIFTY", exp, k, OptionRight.PE, lot)
    legs = [
        OptionStrategyLeg(
            ce, 1, True, None, stop_loss_adverse_points=2.0, target_favorable_points=None
        ),
        OptionStrategyLeg(
            pe, 1, True, None, stop_loss_adverse_points=2.0, target_favorable_points=None
        ),
    ]
    book = OptionMultiLegBook.from_fixed_iv(legs, iv=0.25, risk_free=0.07, dividend_yield=0.0)
    t0 = _ts(date(2026, 1, 5))
    book.step(spot=24800.0, as_of=t0, expiry_date=exp)
    ev = book.step(spot=26500.0, as_of=_ts(date(2026, 1, 6)), expiry_date=exp)
    assert any("SL" in x for x in ev)


def test_option_chain_iv_lookup(tmp_path: Path) -> None:
    p = tmp_path / "chain.csv"
    p.write_text(
        "underlying,expiry,strike,right,iv\n"
        "NIFTY,2026-06-30,25000,CE,0.19\n"
        "NIFTY,2026-06-30,25000,PE,0.21\n",
        encoding="utf-8",
    )
    ch = load_option_chain_csv(p, underlying="NIFTY")
    lot = lot_size_for_index("NIFTY")
    ce = OptionContract("NIFTY", date(2026, 6, 30), 25000.0, OptionRight.CE, lot)
    leg = OptionStrategyLeg(ce, 1, True, None, 100.0, 50.0)
    book = OptionMultiLegBook.from_chain([leg], chain=ch, default_iv=0.18)
    assert book._sigma(ce, 0.5) == pytest.approx(0.19)
