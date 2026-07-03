"""Tests for strategy parameter optimization (grid / random / objectives)."""

from __future__ import annotations

from datetime import date
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
import yaml

from backtester.analytics.performance import PerformanceReport
from backtester.config.optimize_loader import (
    deep_merge,
    load_optimize_job,
    merge_base_with_optimize_overrides,
)
from backtester.config.schema import (
    BacktestConfig,
    BacktestRunConfig,
    DataConfig,
    OutputConfig,
    StrategyConfig,
)
from backtester.runner.optimize import (
    iter_grid_combos,
    metric_raw_value,
    metric_sort_value,
    run_optimization,
    sample_random_params,
    summarize_best,
)


def test_merge_strategy_replaces_params() -> None:
    base = {
        "strategy": {
            "name": "MovingAverageCross",
            "params": {"fast": 10, "slow": 30, "quantity": 2},
        },
        "data": {"symbols": ["X"]},
    }
    overrides = {
        "strategy": {
            "name": "SMACrossover",
            "params": {"fast_window": 8, "slow_window": 25, "quantity": 1},
        },
    }
    merged = merge_base_with_optimize_overrides(base, overrides)
    assert merged["strategy"]["params"] == {"fast_window": 8, "slow_window": 25, "quantity": 1}
    assert "fast" not in merged["strategy"]["params"]


def test_deep_merge_nested() -> None:
    a = {"x": {"y": 1, "z": 2}}
    b = {"x": {"y": 9}}
    assert deep_merge(a, b)["x"] == {"y": 9, "z": 2}


def test_iter_grid_combos() -> None:
    xs = list(iter_grid_combos({"a": [1, 2], "b": [3]}))
    assert len(xs) == 2
    assert {tuple(sorted(d.items())) for d in xs} == {(("a", 1), ("b", 3)), (("a", 2), ("b", 3))}


def test_metric_sort_value_drawdown_and_pf() -> None:
    r = PerformanceReport(
        max_drawdown=0.2, profit_factor=float("inf"), sharpe=0.0, total_return=0.0
    )
    assert metric_sort_value(metric_raw_value(r, "max_drawdown"), "max_drawdown") == pytest.approx(
        -0.2
    )
    raw = metric_raw_value(r, "profit_factor")
    assert metric_sort_value(raw, "profit_factor") > 1e300


def test_sample_random_params_respects_windows() -> None:
    import random

    rng = random.Random(0)
    space = {
        "fast_window": {"type": "int", "low": 3, "high": 8},
        "slow_window": {"type": "int", "low": 10, "high": 20},
    }
    for _ in range(50):
        p = sample_random_params(space, rng)
        assert p is not None
        assert p["fast_window"] < p["slow_window"]


def test_load_optimize_job_rejects_bad_window(tmp_path: Path) -> None:
    base = tmp_path / "base.yaml"
    base.write_text(
        yaml.dump(
            {
                "backtest": {
                    "start_date": "2023-01-02",
                    "end_date": "2024-01-02",
                    "initial_capital": 100000.0,
                },
                "data": {"source": "csv", "path": None, "symbols": ["RELIANCE"]},
                "strategy": {"name": "BuyAndHold", "params": {"quantity": 1}},
                "output": {"directory": str(tmp_path / "o"), "write_charts": False},
                "logging": {"level": "WARNING"},
            }
        ),
        encoding="utf-8",
    )
    optf = tmp_path / "opt.yaml"
    optf.write_text(
        yaml.dump(
            {
                "base_config": "base.yaml",
                "optimization": {
                    "method": "grid",
                    "objective": "sharpe",
                    "in_sample_end": "2025-01-01",
                    "output_directory": "out",
                    "results_csv": "optimization_results.csv",
                },
                "search_space": {"quantity": [1, 2]},
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="in_sample_end"):
        load_optimize_job(optf)


@patch("backtester.runner.backtest.run_from_config")
def test_run_optimization_grid_writes_csv(mock_run: MagicMock, tmp_path: Path) -> None:
    base = tmp_path / "base.yaml"
    base.write_text(
        yaml.dump(
            {
                "backtest": {
                    "start_date": "2023-01-02",
                    "end_date": "2024-06-28",
                    "initial_capital": 100000.0,
                },
                "data": {"source": "csv", "path": None, "symbols": ["RELIANCE"]},
                "strategy": {
                    "name": "SMACrossover",
                    "params": {"fast_window": 5, "slow_window": 20, "quantity": 1},
                },
                "output": {"directory": str(tmp_path / "runs"), "write_charts": False},
                "logging": {"level": "WARNING"},
            }
        ),
        encoding="utf-8",
    )
    optf = tmp_path / "opt.yaml"
    optf.write_text(
        yaml.dump(
            {
                "base_config": "base.yaml",
                "optimization": {
                    "method": "grid",
                    "objective": "total_return",
                    "in_sample_end": "2024-03-29",
                    "output_directory": "opt_results",
                    "results_csv": "optimization_results.csv",
                    "export_trial_artifacts": False,
                },
                "search_space": {"fast_window": [5, 7], "slow_window": [21, 25]},
            }
        ),
        encoding="utf-8",
    )

    def fake_report(_cfg: BacktestConfig, *, export_artifacts: bool = True) -> PerformanceReport:
        fw = int(_cfg.strategy.params["fast_window"])
        return PerformanceReport(
            sharpe=float(fw) / 10.0,
            total_return=0.01 * fw,
            max_drawdown=0.1,
            profit_factor=1.2,
        )

    mock_run.side_effect = fake_report

    job = load_optimize_job(optf)
    rows = run_optimization(job)
    assert len(rows) == 4
    csv_path = job.optimization.output_directory / "optimization_results.csv"
    assert csv_path.is_file()
    text = csv_path.read_text(encoding="utf-8")
    assert "trial_id" in text and "fast_window" in text and "objective_metric" in text
    best = summarize_best(rows)
    assert best is not None
    assert best.params["fast_window"] == 7


@patch("backtester.runner.backtest.run_from_config")
def test_invalid_sma_combo_recorded_without_run(mock_run: MagicMock, tmp_path: Path) -> None:
    base = tmp_path / "base.yaml"
    base.write_text(
        yaml.dump(
            {
                "backtest": {
                    "start_date": "2023-01-02",
                    "end_date": "2024-06-28",
                    "initial_capital": 100000.0,
                },
                "data": {"source": "csv", "path": None, "symbols": ["RELIANCE"]},
                "strategy": {
                    "name": "SMACrossover",
                    "params": {"fast_window": 5, "slow_window": 20, "quantity": 1},
                },
                "output": {"directory": str(tmp_path / "runs"), "write_charts": False},
                "logging": {"level": "WARNING"},
            }
        ),
        encoding="utf-8",
    )
    optf = tmp_path / "opt.yaml"
    optf.write_text(
        yaml.dump(
            {
                "base_config": "base.yaml",
                "optimization": {
                    "method": "grid",
                    "objective": "sharpe",
                    "in_sample_end": "2024-03-29",
                    "output_directory": "opt2",
                    "results_csv": "optimization_results.csv",
                },
                "search_space": {"fast_window": [30], "slow_window": [10]},
            }
        ),
        encoding="utf-8",
    )
    mock_run.reset_mock()
    job = load_optimize_job(optf)
    rows = run_optimization(job)
    assert len(rows) == 1
    assert rows[0].error == "invalid_param_combo_fast_not_below_slow"
    mock_run.assert_not_called()


def test_trial_config_truncates_end_date(tmp_path: Path) -> None:
    from backtester.runner.optimize import _trial_config

    template = BacktestConfig(
        backtest=BacktestRunConfig(
            start_date=date(2023, 1, 2),
            end_date=date(2024, 6, 28),
            initial_capital=100_000.0,
        ),
        data=DataConfig(source="csv", path=None, symbols=["RELIANCE"]),
        strategy=StrategyConfig(
            name="SMACrossover", params={"fast_window": 5, "slow_window": 20, "quantity": 1}
        ),
        output=OutputConfig(directory=Path("runs/x"), write_charts=False),
    )
    cfg = _trial_config(
        template,
        {"fast_window": 8, "slow_window": 22},
        date(2024, 1, 15),
        tmp_path / "trial",
        write_charts=False,
    )
    assert cfg.backtest.end_date == date(2024, 1, 15)
    assert cfg.strategy.params["fast_window"] == 8
    assert cfg.strategy.params["slow_window"] == 22


def test_optimize_job_random_method_validates_space(tmp_path: Path) -> None:
    base = tmp_path / "b.yaml"
    base.write_text(
        yaml.dump(
            {
                "backtest": {
                    "start_date": "2023-01-02",
                    "end_date": "2024-06-28",
                    "initial_capital": 100000.0,
                },
                "data": {"source": "csv", "path": None, "symbols": ["RELIANCE"]},
                "strategy": {
                    "name": "SMACrossover",
                    "params": {"fast_window": 5, "slow_window": 20, "quantity": 1},
                },
                "output": {"directory": str(tmp_path / "o"), "write_charts": False},
                "logging": {"level": "WARNING"},
            }
        ),
        encoding="utf-8",
    )
    optf = tmp_path / "o.yaml"
    optf.write_text(
        yaml.dump(
            {
                "base_config": "b.yaml",
                "optimization": {
                    "method": "random",
                    "objective": "max_drawdown",
                    "in_sample_end": "2024-03-29",
                    "random_trials": 5,
                    "seed": 1,
                    "output_directory": "rout",
                    "results_csv": "optimization_results.csv",
                },
                "search_space": {
                    "fast_window": {"type": "int", "low": 4, "high": 9},
                    "slow_window": {"type": "int", "low": 15, "high": 30},
                },
            }
        ),
        encoding="utf-8",
    )
    with patch("backtester.runner.backtest.run_from_config") as mock_run:
        mock_run.return_value = PerformanceReport(
            sharpe=0.5,
            total_return=0.02,
            max_drawdown=0.15,
            profit_factor=1.1,
        )
        job = load_optimize_job(optf)
        rows = run_optimization(job)
    assert len(rows) == 5
    assert mock_run.call_count == 5
    best = summarize_best(rows)
    assert best is not None


def test_repo_optimize_yaml_loads() -> None:
    repo = Path(__file__).resolve().parents[2]
    p = repo / "config" / "optimize.yaml"
    if not p.is_file():
        pytest.skip("config/optimize.yaml not in workspace")
    job = load_optimize_job(p)
    assert job.optimization.method == "grid"
    assert job.optimization.objective == "sharpe"
    assert job.template.strategy.name == "SMACrossover"
    assert "fast_window" in job.search_space
