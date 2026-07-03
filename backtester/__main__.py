"""Allow ``python -m backtester ...``."""

from __future__ import annotations

from backtester.cli.run import main

if __name__ == "__main__":
    raise SystemExit(main())
