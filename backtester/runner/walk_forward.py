"""Walk-forward optimization: tune on each train window, evaluate OOS on the following test window."""

from __future__ import annotations

import csv
import json
import logging
import math
import shutil
import tempfile
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any

from backtester.analytics.walk_forward_windows import compute_walk_forward_folds
from backtester.config.optimize_schema import ObjectiveMetric
from backtester.config.schema import StrategyConfig
from backtester.config.walk_forward_loader import WalkForwardJob, make_fold_optimize_job
from backtester.runner.optimize import metric_raw_value, run_optimization, summarize_best

logger = logging.getLogger(__name__)

__all__ = ["WalkForwardFoldResult", "collect_overfitting_warnings", "run_walk_forward"]


@dataclass(slots=True)
class WalkForwardFoldResult:
    fold_id: int
    train_start: date
    train_end: date
    test_start: date
    test_end: date
    best_params: dict[str, Any]
    train_best_objective: float | None
    test_sharpe: float | None
    test_total_return: float | None
    test_max_drawdown: float | None
    test_profit_factor: float | None
    test_objective_raw: float | None
    optimization_trials: int
    error: str | None


def collect_overfitting_warnings(
    folds: list[WalkForwardFoldResult],
    objective: ObjectiveMetric,
    *,
    total_trials: int,
) -> list[str]:
    """Heuristic warnings about IS/OOS gaps and search intensity."""
    warnings: list[str] = [
        "Each fold re-optimizes on its train window; strong aggregate OOS metrics can still "
        "reflect regime luck or implicit peeking if the search space is too wide."
    ]
    if total_trials >= 80:
        warnings.append(
            f"Total optimization trials across folds is {total_trials}. Large search budgets "
            "inflate Type-I error (false discovery); prefer narrower grids or theory-driven priors."
        )

    paired_metrics: list[tuple[float, float]] = []
    for f in folds:
        if f.error is not None:
            continue
        t_ins = f.train_best_objective
        t_oos = f.test_objective_raw
        if t_ins is None or t_oos is None:
            continue
        paired_metrics.append((float(t_ins), float(t_oos)))

    if len(paired_metrics) >= 2:
        mt = sum(a for a, _ in paired_metrics) / len(paired_metrics)
        mo = sum(b for _, b in paired_metrics) / len(paired_metrics)
        if objective == "max_drawdown":
            if mo > mt * 1.25 and mt > 1e-9:
                warnings.append(
                    "Mean out-of-sample max drawdown is much worse than tuned in-sample drawdowns."
                )
        else:
            if mt > max(1e-9, abs(mo) * 1.5) and mt > mo + 1e-6:
                warnings.append(
                    "Mean in-sample objective is substantially higher than mean out-of-sample — "
                    "a common overfitting signature."
                )
    return warnings


def run_walk_forward(job: WalkForwardJob) -> tuple[list[WalkForwardFoldResult], list[str]]:
    """Run all folds, write ``walk_forward_results.csv`` and ``walk_forward_report.html``."""
    wf = job.walk_forward
    out = wf.output_directory
    out.mkdir(parents=True, exist_ok=True)

    folds = compute_walk_forward_folds(
        job.template.backtest.start_date,
        job.template.backtest.end_date,
        train_calendar_days=wf.train_calendar_days,
        test_calendar_days=wf.test_calendar_days,
        step_calendar_days=wf.step_calendar_days,
        anchor_start=wf.anchor_start,
    )

    results: list[WalkForwardFoldResult] = []
    total_trials = 0
    oos_returns: list[float] = []

    for fold_id, (ts, te, vs, ve) in enumerate(folds, start=1):
        scratch = Path(tempfile.mkdtemp(prefix=f"bt_wf_{fold_id}_"))
        try:
            ojob = make_fold_optimize_job(job, train_start=ts, train_end=te, scratch_dir=scratch)
            opt_rows = run_optimization(ojob)
            total_trials += len(opt_rows)
            best = summarize_best(opt_rows)
            if best is None or best.error:
                results.append(
                    WalkForwardFoldResult(
                        fold_id=fold_id,
                        train_start=ts,
                        train_end=te,
                        test_start=vs,
                        test_end=ve,
                        best_params={},
                        train_best_objective=None,
                        test_sharpe=None,
                        test_total_return=None,
                        test_max_drawdown=None,
                        test_profit_factor=None,
                        test_objective_raw=None,
                        optimization_trials=len(opt_rows),
                        error="optimization_failed_or_empty",
                    )
                )
                continue

            merged_params = {**dict(job.template.strategy.params), **best.params}
            oos_dir = out / "folds" / f"{fold_id:04d}_oos"
            oos_dir.mkdir(parents=True, exist_ok=True)
            test_cfg = job.template.model_copy(
                update={
                    "backtest": job.template.backtest.model_copy(
                        update={"start_date": vs, "end_date": ve}
                    ),
                    "strategy": StrategyConfig(
                        name=job.template.strategy.name,
                        params=merged_params,
                    ),
                    "output": job.template.output.model_copy(
                        update={
                            "directory": oos_dir,
                            "write_charts": wf.export_fold_artifacts
                            and job.template.output.write_charts,
                        }
                    ),
                }
            )

            from backtester.runner.backtest import run_from_config

            try:
                test_report = run_from_config(
                    test_cfg,
                    export_artifacts=wf.export_fold_artifacts,
                )
            except Exception as exc:
                logger.warning("Fold %d OOS run failed: %s", fold_id, exc)
                results.append(
                    WalkForwardFoldResult(
                        fold_id=fold_id,
                        train_start=ts,
                        train_end=te,
                        test_start=vs,
                        test_end=ve,
                        best_params=dict(best.params),
                        train_best_objective=(
                            float(best.objective_raw) if best.objective_raw is not None else None
                        ),
                        test_sharpe=None,
                        test_total_return=None,
                        test_max_drawdown=None,
                        test_profit_factor=None,
                        test_objective_raw=None,
                        optimization_trials=len(opt_rows),
                        error=str(exc),
                    )
                )
                continue

            tobj = metric_raw_value(test_report, job.optimization.objective)
            results.append(
                WalkForwardFoldResult(
                    fold_id=fold_id,
                    train_start=ts,
                    train_end=te,
                    test_start=vs,
                    test_end=ve,
                    best_params=dict(best.params),
                    train_best_objective=(
                        float(best.objective_raw) if best.objective_raw is not None else None
                    ),
                    test_sharpe=float(test_report.sharpe),
                    test_total_return=float(test_report.total_return),
                    test_max_drawdown=float(test_report.max_drawdown),
                    test_profit_factor=float(test_report.profit_factor),
                    test_objective_raw=float(tobj),
                    optimization_trials=len(opt_rows),
                    error=None,
                )
            )
            oos_returns.append(float(test_report.total_return))
        finally:
            shutil.rmtree(scratch, ignore_errors=True)

    warnings = collect_overfitting_warnings(
        results,
        job.optimization.objective,
        total_trials=total_trials,
    )
    for w in warnings:
        logger.warning("[walk-forward] %s", w)

    csv_path = out / wf.results_csv
    _write_walk_forward_csv(results, csv_path, sorted({k for r in results for k in r.best_params}))
    html_path = out / wf.report_html
    _write_walk_forward_html(
        results,
        warnings,
        job.optimization.objective,
        oos_returns,
        html_path,
    )
    logger.info("Walk-forward complete: %s, %s", csv_path.resolve(), html_path.resolve())
    return results, warnings


def _pf_csv(pf: float | None) -> str | float | None:
    if pf is None:
        return None
    if math.isnan(pf) or pf == float("inf") or pf == float("-inf"):
        return str(pf)
    return pf


def _write_walk_forward_csv(
    rows: list[WalkForwardFoldResult],
    path: Path,
    param_keys: list[str],
) -> None:
    cols = [
        "fold_id",
        "train_start",
        "train_end",
        "test_start",
        "test_end",
        *param_keys,
        "train_best_objective",
        "test_sharpe",
        "test_total_return",
        "test_max_drawdown",
        "test_profit_factor",
        "test_objective_raw",
        "optimization_trials",
        "error",
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            d: dict[str, Any] = {
                "fold_id": r.fold_id,
                "train_start": r.train_start.isoformat(),
                "train_end": r.train_end.isoformat(),
                "test_start": r.test_start.isoformat(),
                "test_end": r.test_end.isoformat(),
                "train_best_objective": r.train_best_objective,
                "test_sharpe": r.test_sharpe,
                "test_total_return": r.test_total_return,
                "test_max_drawdown": r.test_max_drawdown,
                "test_profit_factor": _pf_csv(r.test_profit_factor),
                "test_objective_raw": r.test_objective_raw,
                "optimization_trials": r.optimization_trials,
                "error": r.error,
            }
            for k in param_keys:
                d[k] = r.best_params.get(k, "")
            w.writerow(d)


def _html_escape(s: str) -> str:
    return s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;").replace('"', "&quot;")


def _write_walk_forward_html(
    rows: list[WalkForwardFoldResult],
    warnings: list[str],
    objective: ObjectiveMetric,
    oos_returns: list[float],
    path: Path,
) -> None:
    warn_html = "".join(f"<li>{_html_escape(w)}</li>" for w in warnings)
    fold_rows: list[str] = []
    for r in rows:
        params_s = json.dumps(r.best_params, sort_keys=True) if r.best_params else "{}"
        fold_rows.append(
            "<tr>"
            f"<td>{r.fold_id}</td>"
            f"<td>{r.train_start.isoformat()}</td><td>{r.train_end.isoformat()}</td>"
            f"<td>{r.test_start.isoformat()}</td><td>{r.test_end.isoformat()}</td>"
            f"<td><code>{_html_escape(params_s)}</code></td>"
            f"<td class='num'>{r.train_best_objective if r.train_best_objective is not None else '—'}</td>"
            f"<td class='num'>{r.test_sharpe if r.test_sharpe is not None else '—'}</td>"
            f"<td class='num'>{r.test_total_return if r.test_total_return is not None else '—'}</td>"
            f"<td class='num'>{r.test_objective_raw if r.test_objective_raw is not None else '—'}</td>"
            f"<td>{_html_escape(r.error) if r.error else '—'}</td>"
            "</tr>"
        )
    combined = "—"
    if oos_returns:
        try:
            compounded = math.prod(1.0 + x for x in oos_returns) - 1.0
            combined = f"{compounded * 100:.4f}% (compounded OOS total-return product across folds)"
        except (OverflowError, ValueError):
            combined = "n/a"
    n_sh = sum(1 for r in rows if r.test_sharpe is not None)
    mean_sharpe = (
        sum(float(r.test_sharpe) for r in rows if r.test_sharpe is not None) / n_sh if n_sh else 0.0
    )
    mean_sharpe_str = f"{mean_sharpe:.4f}" if n_sh else "n/a"

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8"/>
  <title>Walk-forward report</title>
  <style>
    body {{ font-family: system-ui, sans-serif; margin: 2rem; max-width: 1100px; }}
    h1 {{ font-size: 1.35rem; }}
    h2 {{ font-size: 1.1rem; margin-top: 1.5rem; }}
    table {{ border-collapse: collapse; width: 100%; margin: 1rem 0; }}
    th, td {{ border: 1px solid #ccc; padding: 0.35rem 0.5rem; text-align: left; font-size: 0.9rem; }}
    th {{ background: #f4f4f4; }}
    td.num {{ text-align: right; font-variant-numeric: tabular-nums; }}
    code {{ font-size: 0.8rem; }}
    .warn {{ background: #fff8e6; border: 1px solid #e6c200; padding: 0.75rem 1rem; }}
  </style>
</head>
<body>
  <h1>Walk-forward analysis</h1>
  <p>Objective used for in-sample selection: <strong>{_html_escape(objective)}</strong>.</p>
  <section class="warn">
    <h2>Overfitting &amp; methodology warnings</h2>
    <ul>{warn_html}</ul>
  </section>
  <h2>Combined out-of-sample (naive)</h2>
  <p><strong>Compounded OOS total return (folds chained multiplicatively):</strong> {_html_escape(str(combined))}</p>
  <p><strong>Mean OOS Sharpe (simple average across folds with data):</strong> {mean_sharpe_str}</p>
  <h2>Folds</h2>
  <table>
    <thead>
      <tr>
        <th>Fold</th><th>Train start</th><th>Train end</th><th>Test start</th><th>Test end</th>
        <th>Best params</th><th>Train best objective</th><th>OOS Sharpe</th><th>OOS total ret</th>
        <th>OOS objective</th><th>Error</th>
      </tr>
    </thead>
    <tbody>{"".join(fold_rows)}</tbody>
  </table>
</body>
</html>
"""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(html, encoding="utf-8")
