"""Shim so the SMA example runs as documented from the repo root.

    python examples/run_sma_backtest.py

Implementation lives in ``backtester.examples.run_sma_backtest`` (install with
``pip install -r requirements.txt`` so ``backtester`` is importable).
"""

from __future__ import annotations

from backtester.examples.run_sma_backtest import main

if __name__ == "__main__":
    raise SystemExit(main())
