"""Load walk-forward YAML (base backtest + rolling windows + search)."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any

from backtester.analytics.walk_forward_windows import compute_walk_forward_folds
from backtester.config.loader import load_raw, resolve_config_paths
from backtester.config.optimize_loader import (
    OptimizeJob,
    merge_base_with_optimize_overrides,
    validate_search_space,
)
from backtester.config.schema import BacktestConfig
from backtester.config.walk_forward_schema import (
    WalkForwardOptSpec,
    WalkForwardSettings,
    WalkForwardYamlRoot,
)

__all__ = ["WalkForwardJob", "load_walk_forward_job", "make_fold_optimize_job"]


@dataclass(frozen=True, slots=True)
class WalkForwardJob:
    """Resolved walk-forward job."""

    template: BacktestConfig
    walk_forward: WalkForwardSettings
    optimization: WalkForwardOptSpec
    search_space: dict[str, Any]
    source_path: Path
    base_path: Path


def load_walk_forward_job(path: str | Path) -> WalkForwardJob:
    p = Path(path).resolve()
    raw = load_raw(p)
    root = WalkForwardYamlRoot.model_validate(raw)

    base_path = Path(root.base_config)
    if not base_path.is_absolute():
        base_path = (p.parent / base_path).resolve()
    if not base_path.is_file():
        raise FileNotFoundError(f"base_config not found: {base_path}")

    base_raw = load_raw(base_path)
    merged = merge_base_with_optimize_overrides(base_raw, root.overrides)
    merged = resolve_config_paths(merged, base_path.parent)
    template = BacktestConfig.model_validate(merged)

    wf = root.walk_forward
    out_dir = wf.output_directory
    out_dir = (p.parent / out_dir).resolve() if not out_dir.is_absolute() else out_dir.resolve()
    wf = wf.model_copy(update={"output_directory": out_dir})

    anchor = wf.anchor_start or template.backtest.start_date
    if anchor < template.backtest.start_date:
        raise ValueError(
            f"walk_forward.anchor_start ({anchor}) must be >= backtest.start_date "
            f"({template.backtest.start_date})"
        )
    if anchor > template.backtest.end_date:
        raise ValueError("walk_forward.anchor_start must be <= backtest.end_date")

    validate_search_space(root.optimization.method, root.search_space)

    folds = compute_walk_forward_folds(
        template.backtest.start_date,
        template.backtest.end_date,
        train_calendar_days=wf.train_calendar_days,
        test_calendar_days=wf.test_calendar_days,
        step_calendar_days=wf.step_calendar_days,
        anchor_start=wf.anchor_start,
    )
    if not folds:
        raise ValueError(
            "No walk-forward folds fit in [backtest.start_date, backtest.end_date] with the "
            "given train/test/step spans. Use a longer history or shorter windows."
        )

    return WalkForwardJob(
        template=template,
        walk_forward=wf,
        optimization=root.optimization,
        search_space=dict(root.search_space),
        source_path=p,
        base_path=base_path,
    )


def make_fold_optimize_job(
    job: WalkForwardJob,
    *,
    train_start: date,
    train_end: date,
    scratch_dir: Path,
) -> OptimizeJob:
    """Build an :class:`OptimizeJob` for optimizing on ``[train_start, train_end]``."""
    tpl = job.template.model_copy(
        update={
            "backtest": job.template.backtest.model_copy(
                update={"start_date": train_start, "end_date": train_end}
            )
        }
    )
    opt_cfg = job.optimization.to_optimization_config(
        in_sample_end=train_end,
        output_directory=scratch_dir,
    )
    return OptimizeJob(
        template=tpl,
        optimization=opt_cfg,
        search_space=dict(job.search_space),
        source_path=job.source_path,
        base_path=job.base_path,
    )
