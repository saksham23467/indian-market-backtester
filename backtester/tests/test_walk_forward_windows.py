"""Tests for walk-forward calendar splitting and YAML loading."""

from __future__ import annotations

from datetime import date, timedelta
from pathlib import Path

import pytest
import yaml

from backtester.analytics.walk_forward_windows import compute_walk_forward_folds
from backtester.config.walk_forward_loader import load_walk_forward_job
from backtester.runner.walk_forward import WalkForwardFoldResult, collect_overfitting_warnings


def test_global_range_invalid() -> None:
    with pytest.raises(ValueError, match="global_end"):
        compute_walk_forward_folds(
            date(2025, 1, 1),
            date(2024, 1, 1),
            train_calendar_days=30,
            test_calendar_days=10,
            step_calendar_days=10,
        )


def test_train_test_windows_adjacent() -> None:
    folds = compute_walk_forward_folds(
        date(2024, 1, 1),
        date(2025, 6, 30),
        train_calendar_days=60,
        test_calendar_days=20,
        step_calendar_days=25,
    )
    assert len(folds) >= 1
    for ts, te, vs, ve in folds:
        assert ts <= te <= date(2025, 6, 30)
        assert vs <= ve <= date(2025, 6, 30)
        assert vs == te + timedelta(days=1)


def test_step_advances_train_start() -> None:
    folds = compute_walk_forward_folds(
        date(2024, 1, 1),
        date(2025, 12, 31),
        train_calendar_days=100,
        test_calendar_days=30,
        step_calendar_days=40,
    )
    assert len(folds) >= 2
    assert folds[1][0] == folds[0][0] + timedelta(days=40)


def test_anchor_first_train_start() -> None:
    folds = compute_walk_forward_folds(
        date(2024, 1, 1),
        date(2025, 12, 31),
        train_calendar_days=80,
        test_calendar_days=20,
        step_calendar_days=30,
        anchor_start=date(2024, 4, 1),
    )
    assert folds[0][0] == date(2024, 4, 1)


def test_no_folds_when_test_exceeds_global_end() -> None:
    folds = compute_walk_forward_folds(
        date(2024, 1, 1),
        date(2024, 2, 15),
        train_calendar_days=40,
        test_calendar_days=40,
        step_calendar_days=5,
    )
    assert folds == []


def test_loader_rejects_when_no_folds(tmp_path: Path) -> None:
    base = tmp_path / "base.yaml"
    base.write_text(
        yaml.dump(
            {
                "backtest": {
                    "start_date": "2024-01-01",
                    "end_date": "2024-02-10",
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
    wf = tmp_path / "wf.yaml"
    wf.write_text(
        yaml.dump(
            {
                "base_config": "base.yaml",
                "walk_forward": {
                    "train_calendar_days": 50,
                    "test_calendar_days": 50,
                    "step_calendar_days": 10,
                    "output_directory": "out",
                    "results_csv": "walk_forward_results.csv",
                    "report_html": "walk_forward_report.html",
                },
                "optimization": {
                    "method": "grid",
                    "objective": "sharpe",
                    "export_trial_artifacts": False,
                },
                "search_space": {"quantity": [1]},
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="No walk-forward folds"):
        load_walk_forward_job(wf)


def test_repo_walk_forward_yaml_loads() -> None:
    repo = Path(__file__).resolve().parents[2]
    p = repo / "config" / "walk_forward.yaml"
    if not p.is_file():
        pytest.skip("config/walk_forward.yaml missing")
    job = load_walk_forward_job(p)
    assert job.walk_forward.train_calendar_days == 200
    assert job.optimization.method == "grid"


def test_overfitting_warnings_high_trial_count() -> None:
    folds = [
        WalkForwardFoldResult(
            fold_id=1,
            train_start=date(2024, 1, 1),
            train_end=date(2024, 6, 1),
            test_start=date(2024, 6, 2),
            test_end=date(2024, 8, 1),
            best_params={"a": 1},
            train_best_objective=2.0,
            test_sharpe=0.5,
            test_total_return=0.01,
            test_max_drawdown=0.1,
            test_profit_factor=1.2,
            test_objective_raw=0.4,
            optimization_trials=1,
            error=None,
        )
    ]
    w = collect_overfitting_warnings(folds, "sharpe", total_trials=100)
    assert any("100" in x for x in w)
