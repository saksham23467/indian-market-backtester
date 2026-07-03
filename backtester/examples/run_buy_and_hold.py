"""Runnable example: buy-and-hold strategy on a basket of NSE equities.

Usage::

    python -m backtester.examples.run_buy_and_hold

This is a skeleton script — the underlying engine is not yet implemented, so
running it will print a notice and exit cleanly.
"""

from __future__ import annotations

import logging
import sys

from backtester.config import load_config
from backtester.config.loader import DEFAULT_CONFIG_PATH
from backtester.core.logging_config import setup_logging
from backtester.strategy.examples import BuyAndHoldStrategy

logger = logging.getLogger(__name__)


def main() -> int:
    """Entry point."""
    try:
        setup_logging(level=logging.INFO)
    except NotImplementedError:
        logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(name)s | %(message)s")

    print(f"[backtester.examples.run_buy_and_hold] config = {DEFAULT_CONFIG_PATH}")

    try:
        config = load_config(DEFAULT_CONFIG_PATH)
        symbols = config.data.symbols
    except NotImplementedError:
        symbols = ["RELIANCE", "TCS", "INFY", "HDFCBANK"]
        print(
            "[backtester.examples.run_buy_and_hold] config loader not yet implemented; "
            f"using default symbols={symbols}"
        )

    strategy = BuyAndHoldStrategy(symbols=symbols)
    print(
        f"[backtester.examples.run_buy_and_hold] strategy = {strategy.strategy_id}, "
        f"symbols = {strategy.symbols}"
    )

    print(
        "[backtester.examples.run_buy_and_hold] engine is not implemented yet; "
        "wire data/portfolio/execution components and call BacktestEngine.run()."
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
