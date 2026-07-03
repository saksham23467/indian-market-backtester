"""Smoke tests for the config package."""

from __future__ import annotations

from datetime import time

import pytest

from backtester.config.market_calendar import (
    MARKET_CLOSE,
    MARKET_OPEN,
    NSE_HOLIDAYS,
    TIMEZONE,
)
from backtester.config.schema import (
    BacktestConfig,
    BacktestRunConfig,
    BrokerageConfig,
    DataConfig,
    ExecutionConfig,
    LoggingConfig,
    MarketConfig,
    SessionConfig,
    StrategyConfig,
)


def test_market_session_is_nse_cash() -> None:
    assert time(9, 15) == MARKET_OPEN
    assert time(15, 30) == MARKET_CLOSE
    assert TIMEZONE.key == "Asia/Kolkata"


def test_holidays_contain_independence_day() -> None:
    from datetime import date

    assert date(2024, 8, 15) in NSE_HOLIDAYS


def test_backtest_run_config_validates_dates() -> None:
    from datetime import date

    with pytest.raises(ValueError):
        BacktestRunConfig(
            start_date=date(2024, 12, 31),
            end_date=date(2024, 1, 1),
            initial_capital=1_000_000.0,
        )


def test_session_config_validates_window() -> None:
    with pytest.raises(ValueError):
        SessionConfig(open=time(15, 30), close=time(9, 15))


def test_data_config_tick_requires_path() -> None:
    from pathlib import Path

    with pytest.raises(ValueError, match="path is required"):
        DataConfig(source="tick_csv", path=None, symbols=["NIFTY"])

    p = Path("/nonexistent/ticks.csv")
    DataConfig(source="tick_csv", path=p, symbols=["NIFTY"])


def test_data_config_tick_resample_only_for_ticks() -> None:
    from pathlib import Path

    with pytest.raises(ValueError, match="tick_resample"):
        DataConfig(
            source="csv",
            path=Path("x.csv"),
            symbols=["NIFTY"],
            tick_resample="1min",
        )


def test_data_config_uppercases_symbols() -> None:
    cfg = DataConfig(source="csv", symbols=["reliance", "  tcs  "])
    assert cfg.symbols == ["RELIANCE", "TCS"]


def test_full_backtest_config_construction() -> None:
    from datetime import date

    cfg = BacktestConfig(
        backtest=BacktestRunConfig(
            start_date=date(2023, 1, 2),
            end_date=date(2024, 12, 31),
            initial_capital=1_000_000.0,
        ),
        data=DataConfig(source="csv", symbols=["RELIANCE"]),
        strategy=StrategyConfig(name="BuyAndHold", params={}),
        execution=ExecutionConfig(
            slippage_bps=5.0,
            brokerage=BrokerageConfig(model="indian_discount"),
        ),
        market=MarketConfig(),
        logging=LoggingConfig(),
    )
    assert cfg.market.exchange == "NSE"
    assert cfg.market.timezone == "Asia/Kolkata"


def test_default_yaml_exists() -> None:
    from backtester.config.loader import DEFAULT_CONFIG_PATH

    assert DEFAULT_CONFIG_PATH.exists()
    assert DEFAULT_CONFIG_PATH.suffix == ".yaml"
