"""Zerodha Kite adapter env parsing and live-trading gate."""

from __future__ import annotations

import pytest

from backtester.broker.zerodha.env import (
    ENABLE_LIVE_TRADING_ENV,
    KITE_ACCESS_TOKEN_ENV,
    KITE_API_KEY_ENV,
    live_trading_enabled,
)
from backtester.broker.zerodha.kite_adapter import KiteAdapter


@pytest.fixture
def kite_env_keys(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(KITE_API_KEY_ENV, "test_api_key")
    monkeypatch.setenv(KITE_ACCESS_TOKEN_ENV, "test_access_token")
    monkeypatch.setenv(ENABLE_LIVE_TRADING_ENV, "false")


def test_connect_requires_api_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(KITE_API_KEY_ENV, raising=False)
    monkeypatch.setenv(KITE_ACCESS_TOKEN_ENV, "tok")
    k = KiteAdapter(load_from_env=True)
    with pytest.raises(RuntimeError, match=KITE_API_KEY_ENV):
        k.connect()


def test_connect_requires_access_token(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(KITE_API_KEY_ENV, "key")
    monkeypatch.delenv(KITE_ACCESS_TOKEN_ENV, raising=False)
    k = KiteAdapter(load_from_env=True)
    with pytest.raises(RuntimeError, match=KITE_ACCESS_TOKEN_ENV):
        k.connect()


def test_place_order_blocked_without_live_flag(
    kite_env_keys: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv(ENABLE_LIVE_TRADING_ENV, "false")
    k = KiteAdapter(load_from_env=True)
    k.connect()
    with pytest.raises(RuntimeError, match="place_order is disabled"):
        k.place_order(
            variety="regular",
            exchange="NSE",
            tradingsymbol="INFY",
            transaction_type="BUY",
            quantity=1,
        )


def test_cancel_order_blocked_without_live_flag(
    kite_env_keys: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv(ENABLE_LIVE_TRADING_ENV, "0")
    k = KiteAdapter(load_from_env=True)
    k.connect()
    with pytest.raises(RuntimeError, match="cancel_order is disabled"):
        k.cancel_order(variety="regular", order_id="123")


def test_subscribe_ticks_not_implemented(kite_env_keys: None) -> None:
    k = KiteAdapter(load_from_env=True)
    k.connect()
    with pytest.raises(NotImplementedError):
        k.subscribe_ticks([12345], lambda _x: None)


def test_live_trading_env_truthy(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(ENABLE_LIVE_TRADING_ENV, "TRUE")
    assert live_trading_enabled() is True
    monkeypatch.setenv(ENABLE_LIVE_TRADING_ENV, "")
    assert live_trading_enabled() is False
