"""Pydantic v2 schemas describing a backtest configuration."""

from __future__ import annotations

import logging
from datetime import date, time
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from backtester.execution.brokerage_calculator import TransactionCostsConfig

logger = logging.getLogger(__name__)

__all__ = [
    "BacktestConfig",
    "BacktestRunConfig",
    "BrokerageConfig",
    "DataConfig",
    "ExecutionConfig",
    "LoggingConfig",
    "MarketConfig",
    "OutputConfig",
    "RiskConfig",
    "SessionConfig",
    "StrategyConfig",
    "TransactionCostsConfig",
]

CostProduct = Literal["equity_delivery", "equity_intraday", "futures", "options"]


class _StrictModel(BaseModel):
    """Base model: forbid extra keys, immutable, validate on assignment."""

    model_config = ConfigDict(
        extra="forbid",
        frozen=True,
        validate_assignment=True,
        str_strip_whitespace=True,
        populate_by_name=True,
    )


class BacktestRunConfig(_StrictModel):
    """High-level run parameters."""

    start_date: date
    end_date: date
    initial_capital: float = Field(gt=0)
    base_currency: Literal["INR"] = "INR"

    @model_validator(mode="after")
    def _check_dates(self) -> BacktestRunConfig:
        if self.end_date < self.start_date:
            raise ValueError(
                f"end_date ({self.end_date}) must be >= start_date ({self.start_date})"
            )
        return self


class DataConfig(_StrictModel):
    """Where to load market data from."""

    source: Literal["csv", "tick_csv", "tick_parquet", "nse", "yfinance"] = "csv"
    path: Path | None = None
    symbols: list[str] = Field(min_length=1)
    timezone: str = "Asia/Kolkata"
    tick_resample: Literal["1min", "3min", "5min", "15min"] | None = None

    @field_validator("symbols")
    @classmethod
    def _upper(cls, v: list[str]) -> list[str]:
        return [s.strip().upper() for s in v]

    @model_validator(mode="after")
    def _tick_options(self) -> DataConfig:
        src = self.source.lower().replace("-", "_")
        if src in ("tick_csv", "tick_parquet") and self.path is None:
            raise ValueError("data.path is required when data.source is tick_csv or tick_parquet")
        if self.tick_resample is not None and src not in ("tick_csv", "tick_parquet"):
            raise ValueError(
                "data.tick_resample is only valid for tick_csv or tick_parquet sources"
            )
        return self


class StrategyConfig(_StrictModel):
    """Strategy selection and free-form parameter dict."""

    name: str
    params: dict[str, Any] = Field(default_factory=dict)


class BrokerageConfig(_StrictModel):
    """Brokerage tariff parameters."""

    model: Literal["indian_discount", "zero", "custom"] = "indian_discount"
    flat_per_order: float = Field(default=20.0, ge=0)
    pct_per_order: float = Field(default=0.0003, ge=0)
    delivery_brokerage_zero: bool = True


class ExecutionConfig(_StrictModel):
    """Execution simulation parameters."""

    slippage_bps: float = Field(default=5.0, ge=0)
    fill_on: Literal["open", "close", "next_open"] = "close"
    volume_participation: float = Field(default=0.25, gt=0.0, le=1.0)
    cost_product: CostProduct = "equity_intraday"
    brokerage: BrokerageConfig = Field(default_factory=BrokerageConfig)
    fill_reference: Literal["bar_open", "last_quote"] = "bar_open"
    synthetic_half_spread_bps: float = Field(
        default=5.0,
        ge=0,
        description="Half-spread each side of mid when bid/ask are absent (last_quote mode).",
    )


class RiskConfig(_StrictModel):
    """Optional :class:`~backtester.portfolio.risk.RiskLimits` (``None`` = no limit)."""

    max_position_size: int | None = None
    max_capital_per_trade: float | None = None
    max_daily_loss_pct: float | None = None
    max_total_drawdown_pct: float | None = None
    max_trades_per_day: int | None = None
    consecutive_losses_for_cooldown: int | None = None
    cooldown_after_losses_seconds: float | None = None
    square_off_hour_ist: int = Field(default=15, ge=0, le=23)
    square_off_minute_ist: int = Field(default=20, ge=0, le=59)

    @model_validator(mode="after")
    def _positive_limits(self) -> RiskConfig:
        if self.max_position_size is not None and self.max_position_size < 1:
            raise ValueError("max_position_size must be >= 1 when set")
        if self.max_capital_per_trade is not None and self.max_capital_per_trade <= 0:
            raise ValueError("max_capital_per_trade must be > 0 when set")
        if self.max_trades_per_day is not None and self.max_trades_per_day < 1:
            raise ValueError("max_trades_per_day must be >= 1 when set")
        if (
            self.consecutive_losses_for_cooldown is not None
            and self.consecutive_losses_for_cooldown < 1
        ):
            raise ValueError("consecutive_losses_for_cooldown must be >= 1 when set")
        if (
            self.cooldown_after_losses_seconds is not None
            and self.cooldown_after_losses_seconds <= 0
        ):
            raise ValueError("cooldown_after_losses_seconds must be > 0 when set")
        return self


class OutputConfig(_StrictModel):
    """Where to write CSV / JSON / HTML / PNG artefacts."""

    directory: Path = Field(default=Path("runs/latest"))
    write_charts: bool = True


class SessionConfig(_StrictModel):
    """Intraday session window."""

    open: time = time(9, 15)
    close: time = time(15, 30)

    @model_validator(mode="after")
    def _check_window(self) -> SessionConfig:
        if self.close <= self.open:
            raise ValueError(f"session close ({self.close}) must be after open ({self.open})")
        return self


class MarketConfig(_StrictModel):
    """Exchange and session settings."""

    exchange: Literal["NSE", "BSE"] = "NSE"
    timezone: str = "Asia/Kolkata"
    session: SessionConfig = Field(default_factory=SessionConfig)


class LoggingConfig(_StrictModel):
    """Logging configuration."""

    level: Literal["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"] = "INFO"
    json_format: bool = Field(default=False, alias="json")


class BacktestConfig(_StrictModel):
    """Top-level configuration object loaded from YAML."""

    backtest: BacktestRunConfig
    data: DataConfig
    strategy: StrategyConfig
    execution: ExecutionConfig = Field(default_factory=ExecutionConfig)
    market: MarketConfig = Field(default_factory=MarketConfig)
    logging: LoggingConfig = Field(default_factory=LoggingConfig)
    risk: RiskConfig = Field(default_factory=RiskConfig)
    output: OutputConfig = Field(default_factory=OutputConfig)
    transaction_costs: TransactionCostsConfig | None = Field(
        default=None,
        description="Optional YAML-driven transaction cost overrides (see default.yaml).",
    )
