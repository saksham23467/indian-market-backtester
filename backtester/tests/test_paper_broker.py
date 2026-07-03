"""Paper broker, config loader, and execution cancel."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

from backtester.broker.logs import PaperLogWriter
from backtester.broker.paper import PaperBroker
from backtester.config.paper_loader import load_paper_config
from backtester.config.paper_schema import PaperFeedConfig, PaperSectionConfig, PaperTradingConfig
from backtester.config.schema import (
    ExecutionConfig,
    LoggingConfig,
    MarketConfig,
    RiskConfig,
    StrategyConfig,
)
from backtester.core.events import MarketEvent, OrderEvent, SignalEvent
from backtester.core.order_types import OrderSide, OrderType
from backtester.execution.simulator import ExecutionSimulator
from backtester.portfolio.manager import PortfolioManager
from backtester.portfolio.risk import RiskLimits, RiskManager

IST = ZoneInfo("Asia/Kolkata")


def _paper_broker(tmp_path: Path) -> PaperBroker:
    log = PaperLogWriter(tmp_path / "logs")
    p = PortfolioManager(initial_capital=1_000_000.0)
    ex = ExecutionSimulator(slippage_bps=0.0, volume_participation=1.0, fill_reference="last_quote")
    risk = RiskManager(limits=RiskLimits())
    return PaperBroker(portfolio=p, execution=ex, risk=risk, log_writer=log)


def test_submit_order_rejected_without_reference_price(tmp_path: Path) -> None:
    b = _paper_broker(tmp_path)
    ts = datetime(2024, 1, 2, 9, 15, tzinfo=IST)
    oid = b.submit_order(
        OrderEvent(
            timestamp=ts,
            symbol="NIFTY",
            order_type=OrderType.MARKET,
            side=OrderSide.BUY,
            quantity=1,
        )
    )
    assert oid == ""


def test_paper_broker_fill_on_next_tick(tmp_path: Path) -> None:
    b = _paper_broker(tmp_path)
    t0 = datetime(2024, 1, 2, 9, 15, 0, tzinfo=IST)
    t1 = datetime(2024, 1, 2, 9, 15, 1, tzinfo=IST)
    b.on_quote(
        MarketEvent(
            timestamp=t0,
            symbol="NIFTY",
            open=100.0,
            high=100.0,
            low=100.0,
            close=100.0,
            volume=1000.0,
            bid=99.9,
            ask=100.1,
            is_tick=True,
        )
    )
    sig_ts = t0
    oe = b.execution.signal_to_order_event(
        SignalEvent(
            timestamp=sig_ts,
            strategy_id="S",
            symbol="NIFTY",
            direction="LONG",
            strength=1.0,
            quantity=1,
        ),
        timestamp=sig_ts,
    )
    oid = b.submit_order(oe)
    assert oid
    b.on_quote(
        MarketEvent(
            timestamp=t1,
            symbol="NIFTY",
            open=101.0,
            high=101.0,
            low=101.0,
            close=101.0,
            volume=1000.0,
            bid=100.9,
            ask=101.1,
            is_tick=True,
        )
    )
    assert b.portfolio.fill_history


def test_try_cancel_pending_order() -> None:
    t0 = datetime(2024, 1, 2, 9, 15, tzinfo=IST)
    sim = ExecutionSimulator(slippage_bps=0.0, volume_participation=1.0)
    o = sim.enqueue_from_signal(
        SignalEvent(
            timestamp=t0,
            strategy_id="S",
            symbol="X",
            direction="LONG",
            strength=1.0,
            quantity=5,
        ),
        timestamp=t0,
    )
    assert sim.try_cancel_pending(o.order_id) is True
    assert sim.pending_orders == ()


def test_load_paper_config_roundtrip(tmp_path: Path) -> None:
    tick = tmp_path / "t.csv"
    tick.write_text(
        "timestamp,symbol,last_price,volume\n"
        "2024-01-02 09:15:00+05:30,NIFTY,21000,1\n"
        "2024-01-02 09:15:01+05:30,NIFTY,21001,1\n",
        encoding="utf-8",
    )
    yml = tmp_path / "paper.yaml"
    yml.write_text(
        f"""
initial_capital: 500000
feed:
  type: csv
  path: {tick.name}
  format: csv
symbols: [NIFTY]
timezone: Asia/Kolkata
strategy:
  name: BuyAndHold
  params:
    quantity: 1
execution:
  slippage_bps: 0
  volume_participation: 1.0
risk: {{}}
market:
  exchange: NSE
logging:
  level: INFO
  json: false
paper:
  logs_directory: ./paper_out
""",
        encoding="utf-8",
    )
    cfg = load_paper_config(yml)
    assert isinstance(cfg, PaperTradingConfig)
    assert cfg.initial_capital == 500_000.0
    assert Path(cfg.feed.path).resolve() == tick.resolve()


def test_paper_trading_config_model(tmp_path: Path) -> None:
    tick = tmp_path / "x.csv"
    tick.write_text("", encoding="utf-8")
    cfg = PaperTradingConfig(
        initial_capital=100.0,
        feed=PaperFeedConfig(type="websocket_mock", path=tick),
        symbols=["nifty"],
        strategy=StrategyConfig(name="BuyAndHold", params={}),
        execution=ExecutionConfig(),
        risk=RiskConfig(),
        market=MarketConfig(),
        logging=LoggingConfig(),
        paper=PaperSectionConfig(logs_directory=Path("logs")),
    )
    assert cfg.symbols == ["NIFTY"]
