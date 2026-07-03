"""FIFO queue used by the backtester to dispatch :class:`~backtester.core.events.Event`."""

from __future__ import annotations

import logging
from queue import Empty, Queue

from backtester.core.events import Event

logger = logging.getLogger(__name__)

__all__ = ["EventQueue"]


class EventQueue:
    """Thin wrapper around :class:`queue.Queue` typed for :class:`Event`.

    The queue is intentionally unbounded for backtest runs (events are produced
    and consumed in lockstep by the engine). For live-trading adaptations, a
    bounded queue with backpressure should be substituted in.
    """

    def __init__(self) -> None:
        self._queue: Queue[Event] = Queue()

    def put(self, event: Event) -> None:
        """Enqueue ``event``."""
        raise NotImplementedError("EventQueue.put is not implemented yet.")

    def get(self, block: bool = False, timeout: float | None = None) -> Event:
        """Dequeue the next event.

        Raises :class:`queue.Empty` if no event is available.
        """
        raise NotImplementedError("EventQueue.get is not implemented yet.")

    def empty(self) -> bool:
        """Return ``True`` if the queue contains no events."""
        raise NotImplementedError("EventQueue.empty is not implemented yet.")

    def qsize(self) -> int:
        """Approximate number of events currently enqueued."""
        raise NotImplementedError("EventQueue.qsize is not implemented yet.")

    def __repr__(self) -> str:
        return f"EventQueue(size={self._queue.qsize()})"


__all__ += ["Empty"]
