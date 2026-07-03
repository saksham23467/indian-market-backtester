"""Pydantic schema for ``paper`` CLI sessions."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from backtester.config.schema import (
    ExecutionConfig,
    LoggingConfig,
    MarketConfig,
    RiskConfig,
    StrategyConfig,
    TransactionCostsConfig,
)

__all__ = ["PaperFeedConfig", "PaperSectionConfig", "PaperTradingConfig"]


class PaperStrictModel(BaseModel):
    model_config = ConfigDict(
        extra="forbid",
        frozen=True,
        validate_assignment=True,
        str_strip_whitespace=True,
        populate_by_name=True,
    )


class PaperFeedConfig(PaperStrictModel):
    """Replay source for paper ticks (no live sockets)."""

    type: Literal["csv", "websocket_mock"] = "csv"
    path: Path
    format: Literal["auto", "csv", "parquet"] = "auto"


class PaperSectionConfig(PaperStrictModel):
    """Paper-only output paths."""

    logs_directory: Path = Field(default=Path("./runs/paper_logs"))


class PaperTradingConfig(PaperStrictModel):
    """YAML root for ``python -m backtester paper --config ...``."""

    initial_capital: float = Field(gt=0)
    feed: PaperFeedConfig
    symbols: list[str] = Field(min_length=1)
    timezone: str = "Asia/Kolkata"
    strategy: StrategyConfig
    execution: ExecutionConfig = Field(default_factory=ExecutionConfig)
    risk: RiskConfig = Field(default_factory=RiskConfig)
    market: MarketConfig = Field(default_factory=MarketConfig)
    logging: LoggingConfig = Field(default_factory=LoggingConfig)
    paper: PaperSectionConfig = Field(default_factory=PaperSectionConfig)
    transaction_costs: TransactionCostsConfig | None = None

    @field_validator("symbols")
    @classmethod
    def _upper_syms(cls, v: list[str]) -> list[str]:
        return [s.strip().upper() for s in v]

    @model_validator(mode="before")
    @classmethod
    def _default_paper_section(cls, data: Any) -> Any:
        if not isinstance(data, dict):
            return data
        data = dict(data)
        if "paper" not in data or data["paper"] is None:
            data["paper"] = {}
        return data
