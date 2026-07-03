"""Zerodha Kite Connect adapter skeleton (optional ``kiteconnect`` package).

Credentials are read **only** from environment variables — never hardcode keys.

**Safety:** :meth:`place_order` and :meth:`cancel_order` raise unless
``ENABLE_LIVE_TRADING`` is set to a truthy value (see
:mod:`backtester.broker.zerodha.env`). Read-only calls may still hit Zerodha
when a valid access token is configured; use a dedicated API key / token pair
and least-privilege practices outside this package.
"""

from __future__ import annotations

import logging
from collections.abc import Callable, Sequence
from datetime import date, datetime
from typing import Any, cast

from . import env as kite_env

logger = logging.getLogger(__name__)

__all__ = ["KiteAdapter"]


class KiteAdapter:
    """Thin wrapper around Zerodha Kite Connect — skeleton with guarded live orders.

    Install the official client::

        pip install "kiteconnect>=4.0"

    Or install this project with the ``zerodha`` extra (see ``pyproject.toml``).

    Environment variables (see ``.env.example`` in the repo root):

    * ``KITE_API_KEY`` — public API key from Kite Connect app.
    * ``KITE_ACCESS_TOKEN`` — session access token (rotate regularly; never commit).
    * ``ENABLE_LIVE_TRADING`` — must be ``true`` / ``1`` / ``yes`` for
      :meth:`place_order` / :meth:`cancel_order` to call the remote API.
    """

    def __init__(
        self,
        *,
        api_key: str | None = None,
        access_token: str | None = None,
        load_from_env: bool = True,
    ) -> None:
        self._api_key = (api_key or "").strip() if api_key is not None else None
        self._access_token = (access_token or "").strip() if access_token is not None else None
        if load_from_env:
            self._api_key = self._api_key or kite_env.read_api_key()
            self._access_token = self._access_token or kite_env.read_access_token()
        self._kite: Any = None
        self._connected = False

    @property
    def connected(self) -> bool:
        return self._connected

    @property
    def kite(self) -> Any:
        """Underlying ``KiteConnect`` instance, or ``None`` if unavailable."""
        return self._kite

    def connect(self) -> None:
        """Validate credentials from the environment and initialise the Kite client.

        Does **not** place orders. If ``kiteconnect`` is not installed, logs a
        warning and leaves ``self.kite`` as ``None`` (other methods stay no-ops
        or raise where documented).
        """
        if not self._api_key:
            raise RuntimeError(
                f"Missing {kite_env.KITE_API_KEY_ENV}. Set it in the environment "
                "(see .env.example); never commit secrets."
            )
        if not self._access_token:
            raise RuntimeError(
                f"Missing {kite_env.KITE_ACCESS_TOKEN_ENV}. Set it in the environment; "
                "never commit secrets."
            )
        try:
            from kiteconnect import KiteConnect
        except ImportError:
            logger.warning(
                "kiteconnect is not installed; KiteAdapter will not call Zerodha. "
                'Install with: pip install "kiteconnect>=4.0" or pip install -e ".[zerodha]"'
            )
            self._kite = None
        else:
            self._kite = KiteConnect(api_key=self._api_key)
            self._kite.set_access_token(self._access_token)
        self._connected = True
        logger.info(
            "KiteAdapter.connect() completed (client initialised: %s)", self._kite is not None
        )

    def fetch_historical_data(
        self,
        instrument_token: int,
        from_date: date | datetime,
        to_date: date | datetime,
        interval: str,
        *,
        continuous: bool = False,
        oi: bool = False,
    ) -> list[dict[str, Any]]:
        """Return OHLCV (and optional OI) candles — delegates to ``kite.historical_data``.

        Read-only relative to order placement; still uses your access token.
        """
        self._require_client()
        assert self._kite is not None
        return cast(
            list[dict[str, Any]],
            self._kite.historical_data(
                instrument_token,
                from_date,
                to_date,
                interval,
                continuous=continuous,
                oi=oi,
            ),
        )

    def subscribe_ticks(
        self,
        instrument_tokens: Sequence[int],
        on_tick: Callable[[dict[str, Any]], None],
    ) -> None:
        """Skeleton for websocket tick subscription (not implemented).

        Real-time streaming belongs in a dedicated process using ``KiteTicker``;
        this method documents the intended surface. Do **not** wire unattended
        strategies to a live ticker without explicit operational review.
        """
        _ = (instrument_tokens, on_tick)
        raise NotImplementedError(
            "subscribe_ticks is a skeleton — implement with kiteconnect.KiteTicker "
            "and your own reconnection / backpressure policy."
        )

    def place_order(self, **params: Any) -> str | dict[str, Any]:
        """Place an order on Zerodha — **blocked** unless ``ENABLE_LIVE_TRADING`` is truthy.

        Parameters are passed through to ``kite.place_order`` (see Zerodha docs).
        """
        self._require_live_trading("place_order")
        self._require_client()
        assert self._kite is not None
        return cast(str | dict[str, Any], self._kite.place_order(**params))

    def cancel_order(self, **params: Any) -> str | dict[str, Any]:
        """Cancel an order — **blocked** unless ``ENABLE_LIVE_TRADING`` is truthy."""
        self._require_live_trading("cancel_order")
        self._require_client()
        assert self._kite is not None
        return cast(str | dict[str, Any], self._kite.cancel_order(**params))

    def get_positions(self) -> dict[str, Any]:
        """Return Zerodha day / net positions payload (read-only API call)."""
        self._require_client()
        assert self._kite is not None
        return cast(dict[str, Any], self._kite.positions())

    def get_margins(self) -> dict[str, Any]:
        """Return margin / fund summary (read-only API call)."""
        self._require_client()
        assert self._kite is not None
        return cast(dict[str, Any], self._kite.margins())

    def _require_client(self) -> None:
        if not self._connected:
            raise RuntimeError("Call connect() before using the Kite adapter.")
        if self._kite is None:
            raise RuntimeError(
                "Kite client is unavailable (install kiteconnect or fix credentials)."
            )

    @staticmethod
    def _require_live_trading(op: str) -> None:
        if not kite_env.live_trading_enabled():
            raise RuntimeError(
                f"{op} is disabled: set {kite_env.ENABLE_LIVE_TRADING_ENV}=true only after "
                "you explicitly intend to send real orders to Zerodha. Default is safe-off."
            )
