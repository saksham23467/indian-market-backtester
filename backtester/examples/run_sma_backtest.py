"""End-to-end SMA crossover backtest (mirrors the CLI sample config).

Run from the repository root::

    python examples/run_sma_backtest.py

Equivalent::

    python -m backtester run --config config/sample_sma.yaml
"""

from __future__ import annotations

import logging
import os
import sys
from pathlib import Path


def _repo_root() -> Path:
    # .../backtester/examples/run_sma_backtest.py -> repo root (parent of package dir)
    return Path(__file__).resolve().parents[2]


def main() -> int:
    os.environ.setdefault("MPLBACKEND", "Agg")
    root = _repo_root()
    cfg_path = root / "config" / "sample_sma.yaml"
    if not cfg_path.is_file():
        print(f"error: missing config {cfg_path}", file=sys.stderr)
        return 2

    from backtester.config.loader import load_config
    from backtester.runner.backtest import run_from_config

    logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(name)s | %(message)s")
    cfg = load_config(cfg_path)
    report = run_from_config(cfg)
    print()
    print(report.summary())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
