"""Black–Scholes price, IV, and Greeks."""

from __future__ import annotations

import math

import pytest

from backtester.options.black_scholes import european_greeks, european_price, implied_volatility


def test_european_call_atm_reference() -> None:
    p = european_price(100.0, 100.0, 1.0, 0.05, 0.0, 0.2, "CE")
    assert p == pytest.approx(10.4506, rel=1e-4)


def test_put_call_parity() -> None:
    S, K, T, r, q, sig = 120.0, 115.0, 0.75, 0.06, 0.01, 0.25
    c = european_price(S, K, T, r, q, sig, "CE")
    p = european_price(S, K, T, r, q, sig, "PE")
    lhs = c - p
    rhs = math.exp(-q * T) * S - math.exp(-r * T) * K
    assert lhs == pytest.approx(rhs, rel=1e-9)


def test_implied_volatility_recovers_sigma() -> None:
    S, K, T, r, q, sig = 100.0, 100.0, 1.0, 0.05, 0.0, 0.18
    mid = european_price(S, K, T, r, q, sig, "CE")
    iv = implied_volatility(mid, S, K, T, r, q, "CE")
    assert iv == pytest.approx(sig, abs=1e-5)


def test_greeks_delta_vega_positive_call() -> None:
    g = european_greeks(100.0, 100.0, 1.0, 0.05, 0.0, 0.2, "CE")
    assert 0.4 < g["delta"] < 0.7
    assert g["vega"] > 0.0
    assert g["gamma"] > 0.0
