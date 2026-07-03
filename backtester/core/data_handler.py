"""Abstract market data producer (no pandas dependency)."""

from __future__ import annotations

import logging
from abc import ABC, abstractmethod
from collections.abc import Iterable, Iterator

from backtester.core.events import MarketEvent

logger = logging.getLogger(__name__)

__all__ = ["DataHandler"]


class DataHandler(ABC):
    """Abstract producer of :class:`MarketEvent` instances.

    Concrete implementations source OHLCV bars or ticks from CSV, parquet,
    APIs, etc., and emit them in chronological order.
    """

    @abstractmethod
    def stream(self) -> Iterator[MarketEvent]:
        """Yield market events in ascending timestamp order until exhausted."""

    @abstractmethod
    def latest_bar(self, symbol: str) -> MarketEvent | None:
        """Return the most recent bar seen for ``symbol`` or ``None``."""

    @abstractmethod
    def latest_bars(self, symbol: str, n: int = 1) -> Iterable[MarketEvent]:
        """Return the last ``n`` bars seen for ``symbol``."""

    @abstractmethod
    def has_more(self) -> bool:
        """Return ``True`` if at least one more bar is available."""

    @property
    @abstractmethod
    def symbols(self) -> tuple[str, ...]:
        """Tuple of all symbols this handler can produce."""
