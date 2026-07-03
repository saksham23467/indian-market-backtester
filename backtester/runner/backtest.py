"""Assemble components from :class:`~backtester.config.schema.BacktestConfig` and run."""

from __future__ import annotations

import logging
from datetime import date, timedelta
from pathlib import Path
from typing import Literal

from backtester.analytics.performance import PerformanceReport
from backtester.config.schema import BacktestConfig, RiskConfig
from backtester.core.data_handler import DataHandler
from backtester.portfolio.risk import RiskLimits, RiskManager
from backtester.strategy.base import BaseStrategy
from backtester.strategy.examples import (
    BuyAndHoldStrategy,
    MovingAverageCrossStrategy,
    SMACrossoverStrategy,
)
from backtester.strategy.momentum import MomentumRSIStrategy
from backtester.strategy.index_options_strategies import (
    BankniftyShortStrangleStrategy,
    NiftyIronCondorStrategy,
    NiftyShortStraddleStrategy,
)

logger = logging.getLogger(__name__)

__all__ = ["build_data_handler", "build_strategy", "risk_limits_from_config", "run_from_config"]


def build_data_handler(cfg: BacktestConfig) -> DataHandler:
    """Construct a :class:`~backtester.core.data_handler.DataHandler` from ``cfg.data``."""
    from backtester.data.csv_handler import CSVDataHandler
    from backtester.ticks.handler import TickDataHandler

    src = cfg.data.source.lower().replace("-", "_")
    data_path = Path(cfg.data.path) if cfg.data.path is not None else None

    if src in ("tick_csv", "tick_parquet"):
        if data_path is None or not data_path.is_file():
            raise FileNotFoundError(
                f"Tick data file not found for source={cfg.data.source!r} path={cfg.data.path!r}"
            )
        fmt: Literal["csv", "parquet"] = "csv" if src == "tick_csv" else "parquet"
        return TickDataHandler(
            path=data_path,
            format=fmt,
            symbols=cfg.data.symbols,
            timezone=cfg.data.timezone,
            resample_rule=cfg.data.tick_resample,
            start_date=cfg.backtest.start_date,
            end_date=cfg.backtest.end_date,
        )

    if data_path is not None and not data_path.is_file():
        logger.warning(
            "Data file not found (%s); using built-in synthetic NIFTY-style OHLCV instead.",
            data_path,
        )
        data_path = None

    return CSVDataHandler(
        path=data_path,
        symbols=cfg.data.symbols,
        timezone=cfg.data.timezone,
        start_date=cfg.backtest.start_date,
        end_date=cfg.backtest.end_date,
        synthetic_start=cfg.backtest.start_date,
        synthetic_end=cfg.backtest.end_date,
    )


def _parse_expiry_param(value: object) -> date:
    if isinstance(value, date):
        return value
    return date.fromisoformat(str(value))


def risk_limits_from_config(rc: RiskConfig) -> RiskLimits:
    """Map YAML :class:`RiskConfig` to :class:`RiskLimits`."""
    cool = None
    if rc.cooldown_after_losses_seconds is not None:
        cool = timedelta(seconds=float(rc.cooldown_after_losses_seconds))
    return RiskLimits(
        max_position_size=rc.max_position_size,
        max_capital_per_trade=rc.max_capital_per_trade,
        max_daily_loss_pct=rc.max_daily_loss_pct,
        max_total_drawdown_pct=rc.max_total_drawdown_pct,
        max_trades_per_day=rc.max_trades_per_day,
        consecutive_losses_for_cooldown=rc.consecutive_losses_for_cooldown,
        cooldown_after_losses=cool,
        square_off_hour_ist=rc.square_off_hour_ist,
        square_off_minute_ist=rc.square_off_minute_ist,
    )


def build_strategy(cfg: BacktestConfig) -> BaseStrategy:
    """Instantiate a built-in strategy from ``cfg.strategy``."""
    name = cfg.strategy.name.strip()
    params = dict(cfg.strategy.params)
    symbols = list(cfg.data.symbols)

    key = name.lower().replace("_", "").replace("-", "")
    if key in ("buyandhold",):
        qty = int(params.get("quantity", 1))
        return BuyAndHoldStrategy(symbols=symbols, quantity=qty)
    if key in ("movingaveragecross",):
        fast = int(params.get("fast", 20))
        slow = int(params.get("slow", 50))
        qty = int(params.get("quantity", 1))
        return MovingAverageCrossStrategy(symbols=symbols, fast=fast, slow=slow, quantity=qty)
    if key in ("smacrossover",):
        fw = int(params.get("fast_window", params.get("fast", 20)))
        sw = int(params.get("slow_window", params.get("slow", 50)))
        qty = int(params.get("quantity", 1))
        return SMACrossoverStrategy(symbols=symbols, fast_window=fw, slow_window=sw, quantity=qty)
    if key in ("momentumrsi", "momentum"):
        return MomentumRSIStrategy(
            symbols=symbols,
            fast_window=int(params.get("fast_window", params.get("fast", 12))),
            slow_window=int(params.get("slow_window", params.get("slow", 26))),
            trend_window=int(params.get("trend_window", params.get("trend", 50))),
            rsi_window=int(params.get("rsi_window", 14)),
            rsi_overbought=float(params.get("rsi_overbought", 70.0)),
            rsi_exit=float(params.get("rsi_exit", 78.0)),
            atr_window=int(params.get("atr_window", 14)),
            atr_stop_mult=float(params.get("atr_stop_mult", 3.0)),
            quantity=int(params.get("quantity", 1)),
        )
    if key in ("niftyshortstraddle",):
        ex = _parse_expiry_param(params["expiry"])
        return NiftyShortStraddleStrategy(
            underlying=str(params.get("underlying", "NIFTY")),
            expiry=ex,
            implied_vol=float(params.get("implied_vol", 0.18)),
            risk_free=float(params.get("risk_free", 0.07)),
            dividend_yield=float(params.get("dividend_yield", 0.0)),
            strike_step=float(params.get("strike_step", 50.0)),
            lots=int(params.get("lots", 1)),
            stop_loss_call_points=params.get("stop_loss_call_points"),
            stop_loss_put_points=params.get("stop_loss_put_points"),
            target_call_points=params.get("target_call_points"),
            target_put_points=params.get("target_put_points"),
        )
    if key in ("bankniftyshortstrangle",):
        ex = _parse_expiry_param(params["expiry"])
        return BankniftyShortStrangleStrategy(
            underlying=str(params.get("underlying", "BANKNIFTY")),
            expiry=ex,
            implied_vol=float(params.get("implied_vol", 0.22)),
            risk_free=float(params.get("risk_free", 0.07)),
            dividend_yield=float(params.get("dividend_yield", 0.0)),
            strike_step=float(params.get("strike_step", 100.0)),
            call_otm_points=float(params.get("call_otm_points", 500.0)),
            put_otm_points=float(params.get("put_otm_points", 500.0)),
            lots=int(params.get("lots", 1)),
            stop_loss_call_points=params.get("stop_loss_call_points"),
            stop_loss_put_points=params.get("stop_loss_put_points"),
            target_call_points=params.get("target_call_points"),
            target_put_points=params.get("target_put_points"),
        )
    if key in ("niftyironcondor",):
        ex = _parse_expiry_param(params["expiry"])
        return NiftyIronCondorStrategy(
            underlying=str(params.get("underlying", "NIFTY")),
            expiry=ex,
            implied_vol=float(params.get("implied_vol", 0.16)),
            risk_free=float(params.get("risk_free", 0.07)),
            dividend_yield=float(params.get("dividend_yield", 0.0)),
            strike_step=float(params.get("strike_step", 50.0)),
            short_wing=float(params.get("short_wing", 200.0)),
            long_wing=float(params.get("long_wing", 400.0)),
            lots=int(params.get("lots", 1)),
            stop_short_call=params.get("stop_short_call"),
            stop_short_put=params.get("stop_short_put"),
            target_short_call=params.get("target_short_call"),
            target_short_put=params.get("target_short_put"),
        )

    raise ValueError(
        f"Unknown strategy {name!r}. Built-ins: BuyAndHold, MovingAverageCross, SMACrossover, "
        "MomentumRSI, NiftyShortStraddle, BankniftyShortStrangle, NiftyIronCondor."
    )


def run_from_config(cfg: BacktestConfig, *, export_artifacts: bool = True) -> PerformanceReport:
    """Wire data, execution, portfolio, risk, strategy, run engine, export analytics."""
    from backtester.analytics.export import export_backtest_analytics
    from backtester.core.engine import BacktestEngine
    from backtester.core.logging_config import setup_logging
    from backtester.execution.brokerage_calculator import BrokerageCalculator
    from backtester.execution.simulator import ExecutionSimulator
    from backtester.portfolio.manager import PortfolioManager

    try:
        setup_logging(level=cfg.logging.level, json=cfg.logging.json_format)
    except NotImplementedError:
        import logging as _logging

        _logging.basicConfig(level=getattr(_logging, cfg.logging.level, _logging.INFO))

    data = build_data_handler(cfg)

    portfolio = PortfolioManager(initial_capital=float(cfg.backtest.initial_capital))
    fill_ref = cfg.execution.fill_reference
    if getattr(data, "uses_quote_fills", False):
        fill_ref = "last_quote"
    execution = ExecutionSimulator(
        slippage_bps=float(cfg.execution.slippage_bps),
        volume_participation=float(cfg.execution.volume_participation),
        exchange=cfg.market.exchange,
        fill_reference=fill_ref,
        synthetic_half_spread_bps=float(cfg.execution.synthetic_half_spread_bps),
    )
    brokerage = BrokerageCalculator.from_optional_transaction_config(cfg.transaction_costs)
    risk = RiskManager(limits=risk_limits_from_config(cfg.risk))
    strategy = build_strategy(cfg)

    engine = BacktestEngine(
        config=cfg,
        data_handler=data,
        strategy=strategy,
        portfolio=portfolio,
        execution_handler=execution,
        risk_manager=risk,
        brokerage_calculator=brokerage,
    )
    logger.info("Starting backtest %s .. %s", cfg.backtest.start_date, cfg.backtest.end_date)
    engine.run()

    out_dir = Path(cfg.output.directory)
    if export_artifacts:
        export_backtest_analytics(
            portfolio,
            out_dir,
            write_charts=cfg.output.write_charts,
        )
    report = PerformanceReport.from_portfolio(portfolio)
    logger.info("Backtest complete; outputs in %s", out_dir.resolve())
    return report
