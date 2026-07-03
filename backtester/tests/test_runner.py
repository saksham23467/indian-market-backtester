"""Tests for YAML loader and config-driven runner."""

from __future__ import annotations

from datetime import date
from pathlib import Path

import pytest
import yaml

from backtester.config.loader import DEFAULT_CONFIG_PATH, load_config, load_raw
from backtester.config.schema import BacktestConfig, DataConfig, OutputConfig, RiskConfig
from backtester.runner.backtest import build_strategy, risk_limits_from_config, run_from_config


def test_load_raw_roundtrip(tmp_path: Path) -> None:
    p = tmp_path / "x.yaml"
    p.write_text("a: 1\nb:\n  c: hello\n", encoding="utf-8")
    d = load_raw(p)
    assert d == {"a": 1, "b": {"c": "hello"}}


def test_load_config_default_packaged_yaml() -> None:
    cfg = load_config(DEFAULT_CONFIG_PATH)
    assert isinstance(cfg, BacktestConfig)
    assert cfg.backtest.initial_capital > 0
    assert len(cfg.data.symbols) >= 1


def test_load_config_resolves_relative_paths(tmp_path: Path) -> None:
    data_dir = tmp_path / "ohlcv"
    data_dir.mkdir()
    csv_path = data_dir / "bars.csv"
    csv_path.write_text(
        "timestamp,symbol,open,high,low,close,volume\n"
        "2023-01-02 09:15:00,XX,100,101,99,100.5,1000\n",
        encoding="utf-8",
    )
    cfg_path = tmp_path / "cfg.yaml"
    cfg_path.write_text(
        yaml.dump(
            {
                "backtest": {
                    "start_date": "2023-01-02",
                    "end_date": "2023-01-02",
                    "initial_capital": 100000.0,
                },
                "data": {"source": "csv", "path": "ohlcv/bars.csv", "symbols": ["XX"]},
                "strategy": {"name": "BuyAndHold", "params": {"quantity": 1}},
                "output": {"directory": "out", "write_charts": False},
            }
        ),
        encoding="utf-8",
    )
    cfg = load_config(cfg_path)
    assert cfg.data.path is not None
    assert cfg.data.path.is_absolute()
    assert cfg.data.path == csv_path.resolve()
    assert cfg.output.directory.is_absolute()


def test_risk_limits_from_config_roundtrip() -> None:
    rc = RiskConfig(max_trades_per_day=5, square_off_hour_ist=15, square_off_minute_ist=20)
    lim = risk_limits_from_config(rc)
    assert lim.max_trades_per_day == 5


def test_build_strategy_buy_and_hold() -> None:
    from backtester.config.schema import (
        BacktestRunConfig,
        StrategyConfig,
    )

    cfg = BacktestConfig(
        backtest=BacktestRunConfig(
            start_date=date(2023, 1, 2),
            end_date=date(2023, 1, 31),
            initial_capital=100_000.0,
        ),
        data=DataConfig(source="csv", path=None, symbols=["RELIANCE"]),
        strategy=StrategyConfig(name="BuyAndHold", params={"quantity": 2}),
        output=OutputConfig(directory=Path("runs/x"), write_charts=False),
    )
    s = build_strategy(cfg)
    assert s.strategy_id == "BuyAndHold"


def test_sample_sma_yaml_validates() -> None:
    repo = Path(__file__).resolve().parents[2]
    p = repo / "config" / "sample_sma.yaml"
    if not p.is_file():
        pytest.skip("config/sample_sma.yaml not present")
    cfg = load_config(p)
    assert cfg.strategy.name == "MovingAverageCross"
    assert "RELIANCE" in cfg.data.symbols
    assert cfg.risk.max_position_size == 500
    assert cfg.execution.slippage_bps == pytest.approx(8.0)


def test_sample_nifty_options_yaml_runs_with_options_overlay(tmp_path: Path) -> None:
    repo = Path(__file__).resolve().parents[2]
    p = repo / "config" / "sample_nifty_options.yaml"
    if not p.is_file():
        pytest.skip("config/sample_nifty_options.yaml not present")
    cfg = load_config(p)
    cfg = cfg.model_copy(
        update={"output": cfg.output.model_copy(update={"directory": tmp_path / "nifty_opt_out"})}
    )
    assert cfg.strategy.name == "NiftyShortStraddle"
    report = run_from_config(cfg, export_artifacts=False)
    assert report.num_trades == 0
    assert abs(float(report.extras.get("options_model_pnl", 0.0))) > 1.0
    assert report.final_equity != pytest.approx(report.initial_capital)
