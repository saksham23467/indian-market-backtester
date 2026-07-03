"""Append-only JSONL logs for paper sessions."""

from __future__ import annotations

import json
import logging
from datetime import datetime
from pathlib import Path
from typing import Any

from backtester.core.events import FillEvent, MarketEvent, OrderEvent

logger = logging.getLogger(__name__)

__all__ = ["PaperLogWriter"]


class PaperLogWriter:
    """Write ``paper_events.jsonl`` and ``paper_equity.csv`` under a directory."""

    def __init__(self, directory: Path) -> None:
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)
        self._events_path = self.directory / "paper_events.jsonl"
        self._equity_path = self.directory / "paper_equity.csv"
        self._equity_header_written = False

    def _append_jsonl(self, record: dict[str, Any]) -> None:
        line = json.dumps(record, default=str, ensure_ascii=False)
        with self._events_path.open("a", encoding="utf-8") as fh:
            fh.write(line + "\n")

    def log_session_start(self, *, config_summary: str) -> None:
        self._append_jsonl(
            {
                "type": "session_start",
                "timestamp": datetime.now().astimezone().isoformat(),
                "config_summary": config_summary,
            }
        )

    def log_session_end(self, *, final_equity: float) -> None:
        self._append_jsonl(
            {
                "type": "session_end",
                "timestamp": datetime.now().astimezone().isoformat(),
                "final_equity": final_equity,
            }
        )

    def log_tick(self, ev: MarketEvent, *, equity: float) -> None:
        self._append_jsonl(
            {
                "type": "tick",
                "timestamp": ev.timestamp.isoformat(),
                "symbol": ev.symbol,
                "close": float(ev.close),
                "equity": equity,
                "is_tick": ev.is_tick,
            }
        )
        if not self._equity_header_written:
            self._equity_path.write_text("timestamp,symbol,equity,close\n", encoding="utf-8")
            self._equity_header_written = True
        with self._equity_path.open("a", encoding="utf-8") as fh:
            fh.write(f"{ev.timestamp.isoformat()},{ev.symbol},{equity:.6f},{float(ev.close):.6f}\n")

    def log_order_submitted(self, order: OrderEvent, *, broker_order_id: str) -> None:
        self._append_jsonl(
            {
                "type": "order_submit",
                "timestamp": order.timestamp.isoformat(),
                "broker_order_id": broker_order_id,
                "symbol": order.symbol,
                "side": str(order.side),
                "quantity": order.quantity,
                "order_type": str(order.order_type),
            }
        )

    def log_order_rejected(self, order: OrderEvent, *, reason: str) -> None:
        self._append_jsonl(
            {
                "type": "order_reject",
                "timestamp": order.timestamp.isoformat(),
                "symbol": order.symbol,
                "reason": reason,
            }
        )

    def log_fill(self, fill: FillEvent) -> None:
        d = {
            "type": "fill",
            "timestamp": fill.timestamp.isoformat(),
            "symbol": fill.symbol,
            "side": str(fill.side),
            "quantity": fill.quantity,
            "fill_price": float(fill.fill_price),
            "commission": float(fill.commission),
            "slippage": float(fill.slippage),
        }
        self._append_jsonl(d)

    def log_cancel(self, order_id: str, *, success: bool) -> None:
        self._append_jsonl(
            {
                "type": "cancel",
                "timestamp": datetime.now().astimezone().isoformat(),
                "order_id": order_id,
                "success": success,
            }
        )
