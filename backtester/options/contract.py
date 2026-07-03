"""Index option contract model and NSE-style symbol parse/format."""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import date
from enum import StrEnum

from backtester.options.constants import INDEX_OPTION_LOT_SIZES

__all__ = [
    "OptionContract",
    "OptionRight",
    "format_nse_index_option_symbol",
    "lot_size_for_index",
    "parse_nse_index_option_symbol",
]


class OptionRight(StrEnum):
    """Call (CE) or put (PE) on NSE index options."""

    CE = "CE"
    PE = "PE"


_MONTH_TO_NUM: dict[str, int] = {
    "JAN": 1,
    "FEB": 2,
    "MAR": 3,
    "APR": 4,
    "MAY": 5,
    "JUN": 6,
    "JUL": 7,
    "AUG": 8,
    "SEP": 9,
    "OCT": 10,
    "NOV": 11,
    "DEC": 12,
}
_NUM_TO_MONTH: dict[int, str] = {v: k for k, v in _MONTH_TO_NUM.items()}

# NIFTY30JUN2525000CE  →  underlying + DD + MMM + YY + strike + CE|PE
_NSE_INDEX_OPT_RE = re.compile(
    r"^(?P<u>[A-Z]{2,12})(?P<dd>\d{1,2})(?P<mon>[A-Z]{3})(?P<yy>\d{2})(?P<k>\d{5,8})(?P<cp>CE|PE)$",
    re.IGNORECASE,
)


@dataclass(frozen=True, slots=True)
class OptionContract:
    """European-style index option on NSE (cash-settled modelling).

    Attributes
    ----------
    underlying :
        Index root symbol, e.g. ``NIFTY``, ``BANKNIFTY``.
    expiry :
        Contract expiry calendar date (exchange schedule not validated here).
    strike :
        Strike in index points.
    right :
        Call ``CE`` or put ``PE``.
    lot_size :
        Exchange lot size (contracts per lot).
    """

    underlying: str
    expiry: date
    strike: float
    right: OptionRight
    lot_size: int

    def __post_init__(self) -> None:
        if self.strike <= 0:
            raise ValueError("strike must be positive")
        if self.lot_size < 1:
            raise ValueError("lot_size must be >= 1")
        u = self.underlying.strip().upper()
        object.__setattr__(self, "underlying", u)


def lot_size_for_index(underlying: str) -> int:
    """Lot size from :data:`backtester.data.symbols.FNO_LOT_SIZES` (placeholder table)."""
    u = underlying.strip().upper()
    if u not in INDEX_OPTION_LOT_SIZES:
        raise KeyError(
            f"No index option lot size configured for {u!r}; extend INDEX_OPTION_LOT_SIZES."
        )
    return int(INDEX_OPTION_LOT_SIZES[u])


def format_nse_index_option_symbol(contract: OptionContract) -> str:
    """Format ``NIFTY30JUN2525000CE``-style token (DD + MMM + YY + strike + CE/PE)."""
    d = contract.expiry
    mon = _NUM_TO_MONTH[d.month]
    yy = d.year % 100
    strike_int = round(contract.strike)
    return f"{contract.underlying}{d.day:02d}{mon}{yy:02d}{strike_int}{contract.right.value}"


def parse_nse_index_option_symbol(symbol: str) -> OptionContract:
    """Parse NSE monthly index option symbol into :class:`OptionContract`."""
    s = symbol.strip().upper()
    m = _NSE_INDEX_OPT_RE.match(s)
    if not m:
        raise ValueError(
            f"Unrecognised index option symbol {symbol!r}; expected pattern like NIFTY30JUN2525000CE"
        )
    u = m.group("u").upper()
    dd = int(m.group("dd"))
    mon = m.group("mon").upper()
    yy = int(m.group("yy"))
    strike = float(m.group("k"))
    cp = OptionRight(m.group("cp").upper())
    if mon not in _MONTH_TO_NUM:
        raise ValueError(f"Invalid month token {mon!r}")
    year = 2000 + yy if yy < 80 else 1900 + yy
    try:
        exp = date(year, _MONTH_TO_NUM[mon], dd)
    except ValueError as exc:
        raise ValueError(f"Invalid expiry from symbol {symbol!r}") from exc
    lot = lot_size_for_index(u)
    return OptionContract(underlying=u, expiry=exp, strike=strike, right=cp, lot_size=lot)
