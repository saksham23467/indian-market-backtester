"""Runner package: config-driven backtests.

Heavy dependencies (e.g. ``pandas`` via :mod:`backtester.data.csv_handler`) are
only imported when :func:`run_from_config` is used, not when importing lightweight
helpers like :func:`build_strategy`.
"""

from __future__ import annotations

from typing import Any

from backtester.runner.backtest import build_strategy, risk_limits_from_config

__all__ = ["build_strategy", "risk_limits_from_config", "run_from_config"]


def __getattr__(name: str) -> Any:
    if name == "run_from_config":
        from backtester.runner.backtest import run_from_config as _run

        return _run
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
