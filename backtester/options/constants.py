"""Lot sizes for index options (keep aligned with ``backtester.data.symbols.FNO_LOT_SIZES``)."""

from __future__ import annotations

from typing import Final

# Subset of NSE F&O index underlyings used by ``options``; duplicate avoids importing
# ``backtester.data`` (whose package ``__init__`` pulls pandas) from option-only modules.
INDEX_OPTION_LOT_SIZES: Final[dict[str, int]] = {
    "NIFTY": 75,
    "BANKNIFTY": 35,
    "FINNIFTY": 65,
    "MIDCPNIFTY": 140,
}

__all__ = ["INDEX_OPTION_LOT_SIZES"]
