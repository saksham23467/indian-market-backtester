"""YAML schema for strategy parameter optimization jobs."""

from __future__ import annotations

from datetime import date
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

ObjectiveMetric = Literal["sharpe", "total_return", "max_drawdown", "profit_factor"]
OptimizationMethod = Literal["grid", "random"]


class OptimizationConfig(BaseModel):
    """Hyperparameters for the optimization driver.

    **Lookahead / overfitting:** Each trial backtest is run only through
    ``in_sample_end`` (inclusive) for scoring. The template config may define a
    longer ``backtest.end_date`` for documentation or follow-on OOS runs; that
    tail is **not** seen by the objective, so tuned parameters are not selected
    using returns after ``in_sample_end``.
    """

    model_config = ConfigDict(extra="forbid", frozen=True, str_strip_whitespace=True)

    method: OptimizationMethod
    objective: ObjectiveMetric
    in_sample_end: date
    random_trials: int = Field(default=30, ge=1, description="Trials for method=random")
    seed: int = Field(default=42, description="RNG seed for random search")
    output_directory: Path = Field(default=Path("runs/optimize"))
    results_csv: str = Field(default="optimization_results.csv", min_length=1)
    export_trial_artifacts: bool = Field(
        default=False,
        description="If true, export CSV/HTML per trial under output_directory.",
    )


class OptimizeYamlRoot(BaseModel):
    """Root mapping for ``config/optimize.yaml``-style files."""

    model_config = ConfigDict(extra="forbid", frozen=True, str_strip_whitespace=True)

    base_config: Path
    overrides: dict[str, Any] = Field(default_factory=dict)
    optimization: OptimizationConfig
    search_space: dict[str, Any] = Field(
        default_factory=dict,
        description="Grid: param -> list of values. Random: param -> {type, low, high}.",
    )

    @model_validator(mode="after")
    def _non_empty_space(self) -> OptimizeYamlRoot:
        if not self.search_space:
            raise ValueError("search_space must be non-empty")
        return self
