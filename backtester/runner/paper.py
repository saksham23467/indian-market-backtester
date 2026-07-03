"""Run a paper session: tick replay, virtual fills, strategy signals, logs."""

from __future__ import annotations

import logging
import tempfile
from datetime import date
from pathlib import Path

from backtester.broker.feeds import iterate_paper_ticks
from backtester.broker.logs import PaperLogWriter
from backtester.broker.paper import PaperBroker
from backtester.config.paper_schema import PaperTradingConfig
from backtester.config.schema import BacktestConfig, BacktestRunConfig, DataConfig, OutputConfig
from backtester.core.logging_config import setup_logging
from backtester.execution.brokerage_calculator import BrokerageCalculator
from backtester.execution.simulator import ExecutionSimulator
from backtester.portfolio.manager import PortfolioManager
from backtester.portfolio.risk import RiskManager
from backtester.runner.backtest import build_strategy, risk_limits_from_config
from backtester.strategy.base import BaseStrategy
from backtester.ticks.handler import TickDataHandler

logger = logging.getLogger(__name__)

__all__ = ["run_paper_trading"]


def _stub_backtest_config_for_strategy(pc: PaperTradingConfig) -> BacktestConfig:
    """Minimal :class:`BacktestConfig` for :func:`build_strategy` (dates unused)."""
    d = date(2024, 1, 2)
    return BacktestConfig(
        backtest=BacktestRunConfig(
            start_date=d,
            end_date=d,
            initial_capital=float(pc.initial_capital),
        ),
        data=DataConfig(source="csv", path=None, symbols=list(pc.symbols), timezone=pc.timezone),
        strategy=pc.strategy,
        execution=pc.execution,
        risk=pc.risk,
        market=pc.market,
        logging=pc.logging,
        output=OutputConfig(directory=Path(tempfile.gettempdir()) / "paper_strategy_stub"),
        transaction_costs=pc.transaction_costs,
    )


def run_paper_trading(cfg: PaperTradingConfig) -> PaperBroker:
    """Execute one paper replay: ticks → broker → strategy signals (if any)."""
    try:
        setup_logging(level=cfg.logging.level, json=cfg.logging.json_format)
    except NotImplementedError:
        import logging as _logging

        _logging.basicConfig(level=getattr(_logging, cfg.logging.level, _logging.INFO))

    tick_path = Path(cfg.feed.path)
    if not tick_path.is_file():
        raise FileNotFoundError(f"tick file not found for paper feed: {tick_path}")

    portfolio = PortfolioManager(initial_capital=float(cfg.initial_capital))
    risk = RiskManager(limits=risk_limits_from_config(cfg.risk))

    fill_ref = cfg.execution.fill_reference
    h_probe = TickDataHandler(
        tick_path,
        format=cfg.feed.format,
        symbols=cfg.symbols,
        timezone=cfg.timezone,
    )
    if getattr(h_probe, "uses_quote_fills", False):
        fill_ref = "last_quote"

    execution = ExecutionSimulator(
        slippage_bps=float(cfg.execution.slippage_bps),
        volume_participation=float(cfg.execution.volume_participation),
        exchange=cfg.market.exchange,
        fill_reference=fill_ref,
        synthetic_half_spread_bps=float(cfg.execution.synthetic_half_spread_bps),
    )

    brokerage = BrokerageCalculator.from_optional_transaction_config(cfg.transaction_costs)

    logs = PaperLogWriter(Path(cfg.paper.logs_directory))
    logs.log_session_start(config_summary=f"feed={cfg.feed.type} path={tick_path}")

    broker = PaperBroker(
        portfolio=portfolio,
        execution=execution,
        risk=risk,
        brokerage=brokerage,
        cost_product=str(cfg.execution.cost_product),
        exchange=cfg.market.exchange,
        timezone=cfg.market.timezone,
        log_writer=logs,
    )

    stub = _stub_backtest_config_for_strategy(cfg)
    strategy: BaseStrategy = build_strategy(stub)
    broker.set_fill_listener(strategy.on_fill)

    feed = iterate_paper_ticks(
        tick_path,
        feed_type=cfg.feed.type,
        symbols=list(cfg.symbols),
        timezone=cfg.timezone,
        format=cfg.feed.format,
    )

    strategy.on_start()
    for ev in feed:
        broker.on_quote(ev)
        eq = broker.account_equity()
        peak = broker.peak_equity
        day_start = broker.day_start_equity

        strategy.on_market_event(ev)
        for sig in strategy.generate_signal():
            oe = execution.signal_to_order_event(sig, timestamp=sig.timestamp)
            res = risk.review_order(
                oe,
                timestamp=ev.timestamp,
                equity=eq,
                peak_equity=peak,
                day_start_equity=day_start,
                positions=portfolio.positions,
                reference_price=float(ev.close),
            )
            if res.allows_execution and res.order is not None:
                ro = res.order
                if hasattr(portfolio, "record_order"):
                    portfolio.record_order(ro)
                working = execution.enqueue_from_order_event(ro)
                logs.log_order_submitted(ro, broker_order_id=working.order_id)

    strategy.on_finish()
    logs.log_session_end(final_equity=broker.account_equity())
    logger.info("Paper session complete; logs in %s", logs.directory.resolve())
    return broker
