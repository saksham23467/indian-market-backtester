"""Strategy parameter search (grid / random) with in-sample scoring."""

from __future__ import annotations

import csv
import itertools
import logging
import math
import random
import tempfile
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any, Literal

from backtester.analytics.performance import PerformanceReport
from backtester.config.optimize_loader import OptimizeJob
from backtester.config.optimize_schema import ObjectiveMetric
from backtester.config.schema import BacktestConfig, StrategyConfig

logger = logging.getLogger(__name__)

__all__ = [
    "OptimizationResultRow",
    "infer_objective_direction",
    "is_better_score",
    "iter_grid_combos",
    "metric_raw_value",
    "metric_sort_value",
    "run_optimization",
    "sample_random_params",
]


@dataclass(slots=True)
class OptimizationResultRow:
    trial_id: int
    params: dict[str, Any]
    sharpe: float | None
    total_return: float | None
    max_drawdown: float | None
    profit_factor: float | None
    objective_raw: float | None
    objective_for_sort: float | None
    error: str | None


def infer_objective_direction(metric: ObjectiveMetric) -> Literal["maximize", "minimize"]:
    return "minimize" if metric == "max_drawdown" else "maximize"


def metric_raw_value(report: PerformanceReport, metric: ObjectiveMetric) -> float:
    if metric == "sharpe":
        return float(report.sharpe)
    if metric == "total_return":
        return float(report.total_return)
    if metric == "max_drawdown":
        return float(report.max_drawdown)
    if metric == "profit_factor":
        return float(report.profit_factor)
    raise ValueError(f"unknown metric {metric!r}")


def metric_sort_value(raw: float, metric: ObjectiveMetric) -> float:
    """Map raw metric to a score where *higher* is always better for ranking."""
    if math.isnan(raw):
        return float("-inf")
    if metric == "max_drawdown":
        return -raw
    if metric == "profit_factor" and raw == float("inf"):
        return 1e308
    return raw


def is_better_score(
    candidate_sort: float,
    best_sort: float | None,
) -> bool:
    """Compare using pre-mapped sort values (higher = always better)."""
    if best_sort is None or math.isnan(best_sort):
        return not math.isnan(candidate_sort)
    if math.isnan(candidate_sort):
        return False
    return candidate_sort > best_sort


def iter_grid_combos(space: dict[str, list[Any]]) -> Iterator[dict[str, Any]]:
    keys = list(space.keys())
    vals = [space[k] for k in keys]
    for combo in itertools.product(*vals):
        yield dict(zip(keys, combo, strict=True))


def sample_random_params(
    space: dict[str, Any],
    rng: random.Random,
    *,
    max_invalid_attempts: int = 10_000,
) -> dict[str, Any] | None:
    """One random draw; returns None if SMA window constraints cannot be met."""
    for _ in range(max_invalid_attempts):
        out: dict[str, Any] = {}
        for name, spec in space.items():
            if not isinstance(spec, dict):
                raise TypeError(f"random search_space[{name!r}] must be a dict")
            t = spec["type"]
            lo, hi = spec["low"], spec["high"]
            if t == "int":
                out[name] = rng.randint(int(lo), int(hi))
            elif t == "float":
                out[name] = rng.uniform(float(lo), float(hi))
            else:
                raise ValueError(f"unsupported type {t!r} for {name!r}")
        if _satisfies_sma_constraints(out):
            return out
    return None


def _satisfies_sma_constraints(params: dict[str, Any]) -> bool:
    """Reject invalid SMA window pairs when both keys are present."""
    fw = params.get("fast_window")
    sw = params.get("slow_window")
    if fw is not None and sw is not None:
        try:
            fi, si = int(fw), int(sw)
        except (TypeError, ValueError):
            return False
        return fi >= 1 and si >= 1 and fi < si
    fa = params.get("fast")
    sl = params.get("slow")
    if fa is not None and sl is not None:
        try:
            fi, si = int(fa), int(sl)
        except (TypeError, ValueError):
            return False
        return fi >= 1 and si >= 1 and fi < si
    return True


def _trial_config(
    template: BacktestConfig,
    params: dict[str, Any],
    window_end: date,
    output_dir: Path,
    *,
    window_start: date | None = None,
    write_charts: bool,
) -> BacktestConfig:
    merged_params = {**dict(template.strategy.params), **params}
    bt = template.backtest
    upd: dict[str, Any] = {"end_date": window_end}
    if window_start is not None:
        upd["start_date"] = window_start
    bt = bt.model_copy(update=upd)
    return template.model_copy(
        update={
            "backtest": bt,
            "strategy": StrategyConfig(
                name=template.strategy.name,
                params=merged_params,
            ),
            "output": template.output.model_copy(
                update={"directory": output_dir, "write_charts": write_charts}
            ),
        }
    )


def run_optimization(job: OptimizeJob) -> list[OptimizationResultRow]:
    """Execute grid or random search; write ``optimization_results.csv``."""
    opt = job.optimization
    out_root = opt.output_directory
    out_root.mkdir(parents=True, exist_ok=True)
    results_path = out_root / opt.results_csv

    rows: list[OptimizationResultRow] = []
    trial_id = 0

    param_iter: Iterable[dict[str, Any]]
    if opt.method == "grid":
        space = {k: list(v) for k, v in job.search_space.items()}
        param_iter = iter_grid_combos(space)
    else:
        rng = random.Random(opt.seed)
        param_iter = _random_trials(job.search_space, opt.random_trials, rng)

    tmp_parent: tempfile.TemporaryDirectory[str] | None = None
    if not opt.export_trial_artifacts:
        tmp_parent = tempfile.TemporaryDirectory(prefix="bt_opt_")

    try:
        for params in param_iter:
            trial_id += 1
            if not _satisfies_sma_constraints(params):
                rows.append(
                    OptimizationResultRow(
                        trial_id=trial_id,
                        params=params,
                        sharpe=None,
                        total_return=None,
                        max_drawdown=None,
                        profit_factor=None,
                        objective_raw=None,
                        objective_for_sort=None,
                        error="invalid_param_combo_fast_not_below_slow",
                    )
                )
                continue

            if opt.export_trial_artifacts:
                trial_out = out_root / "trials" / f"trial_{trial_id:04d}"
                trial_out.mkdir(parents=True, exist_ok=True)
            else:
                assert tmp_parent is not None
                trial_out = Path(tmp_parent.name) / f"trial_{trial_id:04d}"
                trial_out.mkdir(parents=True, exist_ok=True)

            cfg = _trial_config(
                job.template,
                params,
                opt.in_sample_end,
                trial_out,
                window_start=None,
                write_charts=opt.export_trial_artifacts and job.template.output.write_charts,
            )
            row = _run_one_trial(
                trial_id=trial_id,
                params=params,
                cfg=cfg,
                objective=opt.objective,
                export=opt.export_trial_artifacts,
            )
            rows.append(row)
    finally:
        if tmp_parent is not None:
            tmp_parent.cleanup()

    _write_results_csv(
        rows,
        results_path,
        sorted({k for r in rows for k in r.params}),
        objective_metric=opt.objective,
    )
    logger.info("Wrote %s (%d trials)", results_path.resolve(), len(rows))
    return rows


def _random_trials(
    space: dict[str, Any],
    n: int,
    rng: random.Random,
) -> Iterator[dict[str, Any]]:
    seen: set[tuple[Any, ...]] = set()
    produced = 0
    attempts = 0
    max_attempts = n * 1000
    keys = tuple(sorted(space.keys()))
    while produced < n and attempts < max_attempts:
        attempts += 1
        sample = sample_random_params(space, rng)
        if sample is None:
            break
        sig = tuple(sample.get(k) for k in keys)
        if sig in seen:
            continue
        seen.add(sig)
        produced += 1
        yield sample


def _run_one_trial(
    *,
    trial_id: int,
    params: dict[str, Any],
    cfg: BacktestConfig,
    objective: ObjectiveMetric,
    export: bool,
) -> OptimizationResultRow:
    from backtester.runner.backtest import run_from_config

    try:
        report = run_from_config(cfg, export_artifacts=export)
    except Exception as exc:
        logger.warning("Trial %d failed: %s", trial_id, exc)
        return OptimizationResultRow(
            trial_id=trial_id,
            params=params,
            sharpe=None,
            total_return=None,
            max_drawdown=None,
            profit_factor=None,
            objective_raw=None,
            objective_for_sort=None,
            error=str(exc),
        )

    raw = metric_raw_value(report, objective)
    sort_v = metric_sort_value(raw, objective)
    pf_raw = float(report.profit_factor)
    return OptimizationResultRow(
        trial_id=trial_id,
        params=params,
        sharpe=float(report.sharpe),
        total_return=float(report.total_return),
        max_drawdown=float(report.max_drawdown),
        profit_factor=pf_raw,
        objective_raw=raw,
        objective_for_sort=sort_v,
        error=None,
    )


def _json_float(x: float | None) -> str | float | None:
    if x is None:
        return None
    if math.isnan(x) or x == float("inf") or x == float("-inf"):
        return str(x)
    return x


def _write_results_csv(
    rows: list[OptimizationResultRow],
    path: Path,
    param_keys: list[str],
    *,
    objective_metric: ObjectiveMetric,
) -> None:
    base_cols = [
        "trial_id",
        *param_keys,
        "sharpe",
        "total_return",
        "max_drawdown",
        "profit_factor",
        "objective_metric",
        "objective_raw",
        "objective_for_sort",
        "error",
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=base_cols, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            d: dict[str, Any] = {
                "trial_id": r.trial_id,
                "sharpe": _json_float(r.sharpe),
                "total_return": _json_float(r.total_return),
                "max_drawdown": _json_float(r.max_drawdown),
                "profit_factor": _json_float(r.profit_factor),
                "objective_metric": objective_metric,
                "objective_raw": _json_float(r.objective_raw),
                "objective_for_sort": _json_float(r.objective_for_sort),
                "error": r.error,
            }
            for k in param_keys:
                d[k] = r.params.get(k, "")
            w.writerow(d)


def summarize_best(rows: list[OptimizationResultRow]) -> OptimizationResultRow | None:
    """Pick the best row by ``objective_for_sort`` (higher is better)."""
    best: OptimizationResultRow | None = None
    best_sort: float | None = None
    for r in rows:
        if r.error or r.objective_for_sort is None:
            continue
        if is_better_score(r.objective_for_sort, best_sort):
            best = r
            best_sort = r.objective_for_sort
    return best
