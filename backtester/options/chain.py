"""Option chain snapshot loader (CSV) for index options."""

from __future__ import annotations

import csv
from dataclasses import dataclass, field
from datetime import date, datetime
from pathlib import Path
from typing import Any

from backtester.options.contract import OptionRight

__all__ = ["OptionChain", "load_option_chain_csv"]


def _parse_date(s: str) -> date:
    s = s.strip()
    for fmt in ("%Y-%m-%d", "%d-%b-%Y", "%d-%b-%y"):
        try:
            return datetime.strptime(s, fmt).date()
        except ValueError:
            continue
    return date.fromisoformat(s)


@dataclass
class OptionChain:
    """In-memory chain keyed by ``(expiry, strike, right)``."""

    underlying: str
    rows: dict[tuple[date, float, OptionRight], dict[str, Any]] = field(default_factory=dict)

    def mid_iv(self, expiry: date, strike: float, right: OptionRight, *, default: float) -> float:
        key = (expiry, float(strike), right)
        row = self.rows.get(key) or {}
        if "iv" in row:
            return float(row["iv"])
        return float(default)


def load_option_chain_csv(path: str | Path, *, underlying: str | None = None) -> OptionChain:
    """Load CSV with ``expiry``, ``strike``, ``right`` (CE/PE), optional ``iv``, ``bid``, ``ask``, ``underlying``."""
    p = Path(path)
    with p.open(encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        if reader.fieldnames is None:
            raise ValueError("empty csv")
        names = [h.strip() for h in reader.fieldnames]
        lower = {h.lower(): h for h in names}
        need = {"expiry", "strike", "right"}
        if not need.issubset(set(lower)):
            raise ValueError(f"chain csv needs columns {need}, got {reader.fieldnames!r}")

        und_default = underlying.strip().upper() if underlying else None
        rows: dict[tuple[date, float, OptionRight], dict[str, Any]] = {}
        first_u: str | None = None
        for raw in reader:

            def g(key: str, raw_row: dict[str, Any] = raw) -> str:
                col = lower[key]
                return (raw_row.get(col) or "").strip()

            u = g("underlying") if "underlying" in lower else und_default
            if not u:
                raise ValueError(
                    "set underlying= on load_option_chain_csv or add underlying column"
                )
            u = u.upper()
            if first_u is None:
                first_u = u
            elif u != first_u:
                raise ValueError("multiple underlyings in one chain file are not supported")
            exp = _parse_date(g("expiry"))
            strike = float(g("strike"))
            rt = OptionRight(g("right").upper())
            rec: dict[str, Any] = {}
            if "iv" in lower and g("iv"):
                rec["iv"] = float(g("iv"))
            if "bid" in lower and g("bid"):
                rec["bid"] = float(g("bid"))
            if "ask" in lower and g("ask"):
                rec["ask"] = float(g("ask"))
            rows[(exp, strike, rt)] = rec

        assert first_u is not None
        return OptionChain(underlying=first_u, rows=rows)
