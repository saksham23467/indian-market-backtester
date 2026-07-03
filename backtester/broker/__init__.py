"""Broker adapters (paper trading; live connectors may be added later)."""

from __future__ import annotations

from backtester.broker.interface import BrokerInterface
from backtester.broker.paper import PaperBroker
from backtester.broker.zerodha import KiteAdapter

__all__ = ["BrokerInterface", "KiteAdapter", "PaperBroker"]
