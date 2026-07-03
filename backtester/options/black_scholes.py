"""Black–Scholes European pricing, implied volatility, and Greeks (r, q model)."""

from __future__ import annotations

import math
from typing import Literal

from backtester.options.contract import OptionRight

__all__ = [
    "european_greeks",
    "european_price",
    "implied_volatility",
]


def _year_fraction_from_years(T: float) -> float:
    return max(T, 1e-12)


def _d1_d2(
    S: float,
    K: float,
    T: float,
    r: float,
    q: float,
    sigma: float,
) -> tuple[float, float]:
    T = _year_fraction_from_years(T)
    sig = max(sigma, 1e-12)
    vsqrt = sig * math.sqrt(T)
    d1 = (math.log(S / K) + (r - q + 0.5 * sig * sig) * T) / vsqrt
    d2 = d1 - vsqrt
    return d1, d2


def _ncdf(x: float) -> float:
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def european_price(
    S: float,
    K: float,
    T: float,
    r: float,
    q: float,
    sigma: float,
    right: Literal["CE", "PE"] | OptionRight,
) -> float:
    """Risk-neutral European option price (per unit of underlying index). ``T`` in years."""
    if S <= 0 or K <= 0:
        return 0.0
    cp = right.value if isinstance(right, OptionRight) else right
    d1, d2 = _d1_d2(S, K, T, r, q, sigma)
    df_r = math.exp(-r * T)
    df_q = math.exp(-q * T)
    if cp == "CE":
        return df_q * S * _ncdf(d1) - df_r * K * _ncdf(d2)
    return df_r * K * _ncdf(-d2) - df_q * S * _ncdf(-d1)


def european_greeks(
    S: float,
    K: float,
    T: float,
    r: float,
    q: float,
    sigma: float,
    right: Literal["CE", "PE"] | OptionRight,
) -> dict[str, float]:
    """Analytic delta, gamma, theta (per year), vega (per 1.0 vol), rho (per 1.0 rate)."""
    T = _year_fraction_from_years(T)
    sig = max(sigma, 1e-12)
    cp = right.value if isinstance(right, OptionRight) else right
    d1, d2 = _d1_d2(S, K, T, r, q, sigma)
    pdf = math.exp(-0.5 * d1 * d1) / math.sqrt(2.0 * math.pi)
    df_q = math.exp(-q * T)
    df_r = math.exp(-r * T)
    sqrt_t = math.sqrt(T)

    gamma = df_q * pdf / (S * sig * sqrt_t)
    vega = S * df_q * pdf * sqrt_t

    if cp == "CE":
        delta = df_q * _ncdf(d1)
        theta = (
            -df_q * S * pdf * sig / (2.0 * sqrt_t)
            - r * K * df_r * _ncdf(d2)
            + q * S * df_q * _ncdf(d1)
        )
        rho = K * T * df_r * _ncdf(d2)
    else:
        delta = df_q * (_ncdf(d1) - 1.0)
        theta = (
            -df_q * S * pdf * sig / (2.0 * sqrt_t)
            + r * K * df_r * _ncdf(-d2)
            - q * S * df_q * _ncdf(-d1)
        )
        rho = -K * T * df_r * _ncdf(-d2)

    return {
        "delta": float(delta),
        "gamma": float(gamma),
        "theta": float(theta),
        "vega": float(vega),
        "rho": float(rho),
    }


def implied_volatility(
    market_price: float,
    S: float,
    K: float,
    T: float,
    r: float,
    q: float,
    right: Literal["CE", "PE"] | OptionRight,
    *,
    lo: float = 1e-6,
    hi: float = 5.0,
    tol: float = 1e-8,
    max_iter: int = 100,
) -> float:
    """Bisection implied σ in (0, 1] per year; ``market_price`` is per index unit."""
    if market_price <= 0 or S <= 0 or K <= 0 or T <= 0:
        raise ValueError("market_price, S, K, T must be positive for IV")

    cp = right.value if isinstance(right, OptionRight) else right
    df_r = math.exp(-r * T)
    df_q = math.exp(-q * T)
    intrinsic = max(0.0, df_q * S - df_r * K) if cp == "CE" else max(0.0, df_r * K - df_q * S)
    if market_price < intrinsic - 1e-10:
        raise ValueError("market_price below intrinsic; IV undefined")

    def price(sig: float) -> float:
        return european_price(S, K, T, r, q, sig, cp)

    a, b = lo, hi
    pa, pb = price(a), price(b)
    if market_price > pb:
        while market_price > pb and b < 20.0:
            b *= 2.0
            pb = price(b)
    if market_price < pa:
        raise ValueError("market_price too low for bisection bracket")

    for _ in range(max_iter):
        mid = 0.5 * (a + b)
        pm = price(mid)
        if abs(pm - market_price) < tol:
            return mid
        if pm < market_price:
            a = mid
        else:
            b = mid
        if b - a < tol:
            return 0.5 * (a + b)
    return 0.5 * (a + b)
