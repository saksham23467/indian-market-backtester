"""Position dataclass tracking holdings of a single instrument."""

from __future__ import annotations

import logging
from dataclasses import dataclass, field

from backtester.core.events import FillEvent
from backtester.core.order_types import OrderSide

logger = logging.getLogger(__name__)

__all__ = ["Position"]


@dataclass(slots=True)
class Position:
    """Open position in a single symbol.

    Attributes
    ----------
    symbol :
        Trading symbol (NSE / BSE ticker).
    quantity :
        Net signed quantity (positive = long, negative = short).
    avg_price :
        Volume-weighted average entry price (absolute price, long or short legs).
    realised_pnl :
        Cumulative realised PnL for this symbol (in INR).
    fees_paid :
        Cumulative brokerage + statutory fees paid (in INR).
    last_price :
        Last mark-to-market reference used for exposure / unrealised PnL.
    """

    symbol: str
    quantity: int = 0
    avg_price: float = 0.0
    realised_pnl: float = 0.0
    fees_paid: float = 0.0
    last_price: float = field(default=0.0, repr=False)

    @property
    def is_long(self) -> bool:
        return self.quantity > 0

    @property
    def is_short(self) -> bool:
        return self.quantity < 0

    @property
    def is_flat(self) -> bool:
        return self.quantity == 0

    def market_value(self, mark_price: float) -> float:
        """Mark-to-market notional value (signed) at ``mark_price``."""
        if self.quantity == 0:
            return 0.0
        return float(self.quantity) * mark_price

    def unrealised_pnl(self, mark_price: float) -> float:
        """Unrealised PnL at ``mark_price`` (in INR)."""
        if self.quantity == 0:
            return 0.0
        return (mark_price - self.avg_price) * float(self.quantity)

    def apply_fill(self, fill: FillEvent) -> float:
        """Update the position for ``fill`` (avg price, quantity, realised PnL).

        Adds ``commission + slippage`` to :attr:`fees_paid`.

        Returns
        -------
        float
            Increment to realised PnL attributed to this fill (excluding fees).
        """
        fees = fill.commission + fill.slippage
        self.fees_paid += fees

        dq = fill.quantity
        px = fill.fill_price
        if dq <= 0:
            logger.warning("Ignoring non-positive fill quantity for %s", fill.symbol)
            return 0.0

        realised_before = self.realised_pnl

        if fill.side == OrderSide.BUY:
            self._apply_buy(dq, px)
        else:
            self._apply_sell(dq, px)

        return self.realised_pnl - realised_before

    def _apply_buy(self, dq: int, px: float) -> None:
        if self.quantity >= 0:
            self._add_long(dq, px)
            return

        short_abs = -self.quantity
        cover = min(dq, short_abs)
        if cover:
            self.realised_pnl += (self.avg_price - px) * cover
            self.quantity += cover

        remainder = dq - cover
        if remainder > 0:
            if self.quantity == 0:
                self.quantity = remainder
                self.avg_price = px
            else:
                self._add_long(remainder, px)

    def _apply_sell(self, dq: int, px: float) -> None:
        if self.quantity <= 0:
            self._add_short(dq, px)
            return

        close_long = min(dq, self.quantity)
        if close_long:
            self.realised_pnl += (px - self.avg_price) * close_long
            self.quantity -= close_long

        remainder = dq - close_long
        if remainder > 0:
            if self.quantity == 0:
                self.quantity = -remainder
                self.avg_price = px
            else:
                self._add_short(remainder, px)

    def _add_long(self, dq: int, px: float) -> None:
        if self.quantity == 0:
            self.quantity = dq
            self.avg_price = px
            return
        total_cost = self.quantity * self.avg_price + dq * px
        self.quantity += dq
        self.avg_price = total_cost / self.quantity

    def _add_short(self, dq: int, px: float) -> None:
        if self.quantity == 0:
            self.quantity = -dq
            self.avg_price = px
            return
        short_abs = abs(self.quantity)
        total = short_abs * self.avg_price + dq * px
        self.quantity -= dq
        self.avg_price = total / abs(self.quantity)
