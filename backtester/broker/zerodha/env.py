"""Environment variable names and helpers for Zerodha Kite (no secrets in code)."""

from __future__ import annotations

import os

# Public constants — use these instead of string literals across the codebase.
KITE_API_KEY_ENV = "KITE_API_KEY"
KITE_ACCESS_TOKEN_ENV = "KITE_ACCESS_TOKEN"
ENABLE_LIVE_TRADING_ENV = "ENABLE_LIVE_TRADING"

__all__ = [
    "ENABLE_LIVE_TRADING_ENV",
    "KITE_ACCESS_TOKEN_ENV",
    "KITE_API_KEY_ENV",
    "live_trading_enabled",
    "read_access_token",
    "read_api_key",
]


def live_trading_enabled() -> bool:
    """Return ``True`` only when ``ENABLE_LIVE_TRADING`` is explicitly truthy.

    Default is **off** (missing or empty env → ``False``).
    Accepted truthy values: ``1``, ``true``, ``yes`` (case-insensitive).
    """
    raw = os.environ.get(ENABLE_LIVE_TRADING_ENV, "")
    return raw.strip().lower() in ("1", "true", "yes")


def read_api_key() -> str | None:
    v = os.environ.get(KITE_API_KEY_ENV, "").strip()
    return v or None


def read_access_token() -> str | None:
    v = os.environ.get(KITE_ACCESS_TOKEN_ENV, "").strip()
    return v or None
