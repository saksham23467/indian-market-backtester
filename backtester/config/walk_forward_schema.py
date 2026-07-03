"""YAML schema for walk-forward optimization + out-of-sample evaluation."""

from __future__ import annotations

from datetime import date
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, model_validator

from backtester.config.optimize_schema import (
    ObjectiveMetric,
    OptimizationConfig,
    OptimizationMethod,
)

__all__ = ["WalkForwardOptSpec", "WalkForwardSettings", "WalkForwardYamlRoot"]


class WalkForwardOptSpec(BaseModel):
    """Optimization driver options (same as standalone optimize, minus paths / in-sample end)."""

    model_config = ConfigDict(extra="forbid", frozen=True, str_strip_whitespace=True)

    method: OptimizationMethod
    objective: ObjectiveMetric
    random_trials: int = Field(default=30, ge=1)
    seed: int = Field(default=42)
    export_trial_artifacts: bool = Field(default=False)

    def to_optimization_config(
        self,
        *,
        in_sample_end: date,
        output_directory: Path,
        results_csv: str = "optimization_results.csv",
    ) -> OptimizationConfig:
        return OptimizationConfig(
            method=self.method,
            objective=self.objective,
            in_sample_end=in_sample_end,
            random_trials=self.random_trials,
            seed=self.seed,
            output_directory=output_directory,
            results_csv=results_csv,
            export_trial_artifacts=self.export_trial_artifacts,
        )


class WalkForwardSettings(BaseModel):
    """Rolling train / test calendar windows (inclusive dates)."""

    model_config = ConfigDict(extra="forbid", frozen=True, str_strip_whitespace=True)

    train_calendar_days: int = Field(ge=1, description="Inclusive length of each train window")
    test_calendar_days: int = Field(ge=1, description="Inclusive length of each test window")
    step_calendar_days: int = Field(
        ge=1,
        description="Train start advances by this many calendar days between folds",
    )
    anchor_start: date | None = Field(
        default=None,
        description="First train window start; default = merged backtest.start_date",
    )
    output_directory: Path = Field(default=Path("runs/walk_forward"))
    results_csv: str = Field(default="walk_forward_results.csv", min_length=1)
    report_html: str = Field(default="walk_forward_report.html", min_length=1)
    export_fold_artifacts: bool = Field(
        default=False,
        description="If true, export full analytics for each OOS test under the output directory.",
    )


class WalkForwardYamlRoot(BaseModel):
    """Root mapping for ``config/walk_forward.yaml``."""

    model_config = ConfigDict(extra="forbid", frozen=True, str_strip_whitespace=True)

    base_config: Path
    overrides: dict[str, Any] = Field(default_factory=dict)
    walk_forward: WalkForwardSettings
    optimization: WalkForwardOptSpec
    search_space: dict[str, Any] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _non_empty_space(self) -> WalkForwardYamlRoot:
        if not self.search_space:
            raise ValueError("search_space must be non-empty")
        return self
