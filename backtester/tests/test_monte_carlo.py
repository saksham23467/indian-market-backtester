"""Tests for Monte Carlo trade reshuffling (reproducibility and resolution)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from backtester.runner.monte_carlo import (
    MonteCarloConfig,
    load_trade_net_increments,
    percentile,
    resolve_run_directory,
    run_monte_carlo_trade_shuffle,
)


def test_resolve_run_directory(tmp_path: Path) -> None:
    run = tmp_path / "my_run"
    run.mkdir()
    (run / "trades.csv").write_text(
        "timestamp,symbol,quantity,side,price,realized_pnl,commission,slippage\n"
        "2024-01-01T10:00:00,XX,1,BUY,100,0,0,0\n",
        encoding="utf-8",
    )
    assert resolve_run_directory(str(run), base=tmp_path) == run.resolve()
    assert resolve_run_directory("my_run", base=tmp_path) == run.resolve()


def test_percentile_edges() -> None:
    assert percentile([1.0], 0.5) == 1.0
    assert percentile([1.0, 3.0], 0.5) == 2.0


def test_bootstrap_reproducible_with_seed(tmp_path: Path) -> None:
    run = tmp_path / "r1"
    run.mkdir()
    (run / "metrics.json").write_text(
        json.dumps({"initial_capital": 100_000.0, "final_equity": 100_500.0}),
        encoding="utf-8",
    )
    (run / "trades.csv").write_text(
        "timestamp,symbol,quantity,side,price,realized_pnl,commission,slippage\n"
        "2024-01-02T10:00:00,XX,1,BUY,100,500,10,2\n"
        "2024-01-03T10:00:00,XX,1,SELL,101,-200,5,1\n",
        encoding="utf-8",
    )

    incs = load_trade_net_increments(run)
    assert incs == [488.0, -206.0]

    cfg1 = MonteCarloConfig(
        run_directory=run, simulations=200, seed=12345, ruin_threshold=0.0, mode="bootstrap"
    )
    cfg2 = MonteCarloConfig(
        run_directory=run, simulations=200, seed=12345, ruin_threshold=0.0, mode="bootstrap"
    )
    rows_a, _ = run_monte_carlo_trade_shuffle(cfg1)
    rows_b, _ = run_monte_carlo_trade_shuffle(cfg2)
    assert [r["final_capital"] for r in rows_a] == [r["final_capital"] for r in rows_b]
    assert [r["max_drawdown"] for r in rows_a] == [r["max_drawdown"] for r in rows_b]

    cfg3 = MonteCarloConfig(
        run_directory=run, simulations=200, seed=99999, ruin_threshold=0.0, mode="bootstrap"
    )
    rows_c, _ = run_monte_carlo_trade_shuffle(cfg3)
    assert [r["final_capital"] for r in rows_a] != [r["final_capital"] for r in rows_c]


def test_permute_fixed_terminal_capital(tmp_path: Path) -> None:
    run = tmp_path / "r2"
    run.mkdir()
    (run / "metrics.json").write_text(json.dumps({"initial_capital": 10_000.0}), encoding="utf-8")
    (run / "trades.csv").write_text(
        "timestamp,symbol,quantity,side,price,realized_pnl,commission,slippage\n"
        "2024-01-02T10:00:00,XX,1,BUY,100,100,0,0\n"
        "2024-01-03T10:00:00,XX,1,SELL,101,-50,0,0\n",
        encoding="utf-8",
    )
    cfg = MonteCarloConfig(run_directory=run, simulations=50, seed=7, mode="permute")
    rows, summary = run_monte_carlo_trade_shuffle(cfg)
    expected_final = 10_000.0 + 100.0 - 50.0
    for r in rows:
        assert r["final_capital"] == pytest.approx(expected_final)
    assert summary.final_capital_p50 == pytest.approx(expected_final)
