"""Option contract parse/format."""

from __future__ import annotations

from datetime import date

import pytest

from backtester.options.contract import (
    OptionContract,
    OptionRight,
    format_nse_index_option_symbol,
    parse_nse_index_option_symbol,
)


def test_parse_nse_index_option_symbol() -> None:
    c = parse_nse_index_option_symbol("NIFTY30JUN2525000CE")
    assert c.underlying == "NIFTY"
    assert c.expiry == date(2025, 6, 30)
    assert c.strike == 25000.0
    assert c.right == OptionRight.CE
    assert c.lot_size == 75


def test_format_roundtrip() -> None:
    c = OptionContract(
        underlying="BANKNIFTY",
        expiry=date(2025, 7, 31),
        strike=52000.0,
        right=OptionRight.PE,
        lot_size=35,
    )
    s = format_nse_index_option_symbol(c)
    c2 = parse_nse_index_option_symbol(s)
    assert c2.underlying == "BANKNIFTY"
    assert c2.expiry == c.expiry
    assert c2.strike == pytest.approx(52000.0)
    assert c2.right == OptionRight.PE
