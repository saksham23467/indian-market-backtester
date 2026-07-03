"""Load optimization YAML: merge base backtest config + validate windows."""

from __future__ import annotations

import copy
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from backtester.config.loader import load_raw, resolve_config_paths
from backtester.config.optimize_schema import OptimizationConfig, OptimizeYamlRoot
from backtester.config.schema import BacktestConfig

logger = logging.getLogger(__name__)

__all__ = [
    "OptimizeJob",
    "deep_merge",
    "load_optimize_job",
    "merge_base_with_optimize_overrides",
    "validate_search_space",
]


def deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    """Recursively merge ``override`` into a copy of ``base`` (dict values only)."""
    out = copy.deepcopy(base)
    for key, val in override.items():
        if key in out and isinstance(out[key], dict) and isinstance(val, dict):
            out[key] = deep_merge(out[key], val)
        else:
            out[key] = copy.deepcopy(val)
    return out


def merge_base_with_optimize_overrides(
    base_raw: dict[str, Any], overrides: dict[str, Any]
) -> dict[str, Any]:
    """Like :func:`deep_merge`, but top-level ``strategy`` is replaced wholesale when given.

    This avoids leaving stale keys (e.g. ``fast`` / ``slow``) in ``strategy.params`` when
    switching to ``SMACrossover`` with ``fast_window`` / ``slow_window``.
    """
    merged = deep_merge(base_raw, {k: v for k, v in overrides.items() if k != "strategy"})
    if "strategy" in overrides:
        merged["strategy"] = copy.deepcopy(overrides["strategy"])
    return merged


@dataclass(frozen=True, slots=True)
class OptimizeJob:
    """Resolved optimization job."""

    template: BacktestConfig
    optimization: OptimizationConfig
    search_space: dict[str, Any]
    source_path: Path
    base_path: Path


def load_optimize_job(path: str | Path) -> OptimizeJob:
    """Load ``optimize.yaml``: merge ``base_config`` + ``overrides``, validate IS end."""
    p = Path(path).resolve()
    raw = load_raw(p)
    root = OptimizeYamlRoot.model_validate(raw)

    base_path = Path(root.base_config)
    if not base_path.is_absolute():
        base_path = (p.parent / base_path).resolve()
    if not base_path.is_file():
        raise FileNotFoundError(f"base_config not found: {base_path}")

    base_raw = load_raw(base_path)
    merged = merge_base_with_optimize_overrides(base_raw, root.overrides)
    merged = resolve_config_paths(merged, base_path.parent)
    template = BacktestConfig.model_validate(merged)

    opt = root.optimization
    out_dir = opt.output_directory
    out_dir = (p.parent / out_dir).resolve() if not out_dir.is_absolute() else out_dir.resolve()
    opt = opt.model_copy(update={"output_directory": out_dir})
    if opt.in_sample_end < template.backtest.start_date:
        raise ValueError(
            f"optimization.in_sample_end ({opt.in_sample_end}) must be "
            f">= backtest.start_date ({template.backtest.start_date})"
        )
    if opt.in_sample_end > template.backtest.end_date:
        raise ValueError(
            f"optimization.in_sample_end ({opt.in_sample_end}) must be "
            f"<= backtest.end_date ({template.backtest.end_date})"
        )
    if opt.in_sample_end >= template.backtest.end_date:
        logger.warning(
            "in_sample_end equals or exceeds backtest.end_date: no post-sample "
            "hold-out in the template; objective still uses only bars through "
            "in_sample_end, but there is no unused tail in this config."
        )

    validate_search_space(root.optimization.method, root.search_space)
    return OptimizeJob(
        template=template,
        optimization=opt,
        search_space=dict(root.search_space),
        source_path=p,
        base_path=base_path,
    )


def validate_search_space(method: str, space: dict[str, Any]) -> None:
    if method == "grid":
        for name, vals in space.items():
            if not isinstance(vals, list) or len(vals) == 0:
                raise ValueError(f"grid search_space[{name!r}] must be a non-empty list")
        return
    if method == "random":
        for name, spec in space.items():
            if not isinstance(spec, dict):
                raise ValueError(f"random search_space[{name!r}] must be a mapping")
            t = spec.get("type")
            if t not in ("int", "float"):
                raise ValueError(f"random search_space[{name!r}].type must be 'int' or 'float'")
            if "low" not in spec or "high" not in spec:
                raise ValueError(f"random search_space[{name!r}] needs low and high")
        return
    raise ValueError(f"unknown method {method!r}")
