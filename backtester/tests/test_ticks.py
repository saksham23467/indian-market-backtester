"""Tick CSV/Parquet loading, resampling, and tick-aware execution (requires pandas)."""

from __future__ import annotations

from datetime import date, datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd
import pytest

from backtester.config.schema import (
    BacktestConfig,
    BacktestRunConfig,
    DataConfig,
    ExecutionConfig,
    LoggingConfig,
    MarketConfig,
    OutputConfig,
    RiskConfig,
    StrategyConfig,
)
from backtester.core.events import MarketEvent, SignalEvent
from backtester.core.order_types import OrderSide
from backtester.execution.simulator import ExecutionSimulator
from backtester.runner.backtest import build_data_handler
from backtester.ticks.exceptions import TickMissingColumnsError
from backtester.ticks.handler import TickDataHandler
from backtester.ticks.load import load_tick_csv, load_ticks
from backtester.ticks.resample import resample_ticks_to_ohlcv

IST = ZoneInfo("Asia/Kolkata")


def _tick_row(
    ts: datetime, sym: str, price: float, vol: float, **kwargs: float
) -> dict[str, object]:
    row: dict[str, object] = {
        "timestamp": ts,
        "symbol": sym,
        "last_price": price,
        "volume": vol,
    }
    row.update(kwargs)
    return row


def test_load_tick_csv_required_columns(tmp_path: Path) -> None:
    p = tmp_path / "t.csv"
    df = pd.DataFrame(
        [
            _tick_row(datetime(2024, 1, 2, 9, 15, tzinfo=IST), "NIFTY", 21000.0, 1.0),
            _tick_row(datetime(2024, 1, 2, 9, 15, 5, tzinfo=IST), "NIFTY", 21001.0, 2.0),
        ]
    )
    df.to_csv(p, index=False)
    out = load_tick_csv(p, timezone="Asia/Kolkata")
    assert len(out) == 2
    assert list(out.columns)[:4] == ["timestamp", "symbol", "last_price", "volume"]


def test_load_tick_csv_missing_column_raises(tmp_path: Path) -> None:
    p = tmp_path / "bad.csv"
    pd.DataFrame([{"timestamp": "2024-01-02 09:15:00+05:30", "symbol": "X", "volume": 1}]).to_csv(
        p, index=False
    )
    with pytest.raises(TickMissingColumnsError):
        load_ticks(p, format="csv", timezone="Asia/Kolkata")


def test_resample_1min_ohlcv(tmp_path: Path) -> None:
    p = tmp_path / "t.csv"
    base = datetime(2024, 1, 2, 9, 15, tzinfo=IST)
    df = pd.DataFrame(
        [
            _tick_row(base, "NIFTY", 100.0, 10.0),
            _tick_row(base.replace(second=30), "NIFTY", 101.0, 5.0),
            _tick_row(base.replace(minute=16), "NIFTY", 102.0, 3.0),
        ]
    )
    df.to_csv(p, index=False)
    ticks = load_tick_csv(p, timezone="Asia/Kolkata")
    bars = resample_ticks_to_ohlcv(ticks, "1min")
    assert len(bars) == 2
    row0 = bars.iloc[0]
    assert float(row0["open"]) == pytest.approx(100.0)
    assert float(row0["high"]) == pytest.approx(101.0)
    assert float(row0["low"]) == pytest.approx(100.0)
    assert float(row0["close"]) == pytest.approx(101.0)
    assert float(row0["volume"]) == pytest.approx(15.0)
    row1 = bars.iloc[1]
    assert float(row1["open"]) == pytest.approx(102.0)


def test_tick_handler_raw_stream_flags_ticks(tmp_path: Path) -> None:
    p = tmp_path / "t.csv"
    df = pd.DataFrame(
        [
            _tick_row(
                datetime(2024, 1, 2, 9, 15, tzinfo=IST), "NIFTY", 100.0, 1.0, bid=99.9, ask=100.1
            ),
            _tick_row(datetime(2024, 1, 2, 9, 15, 1, tzinfo=IST), "NIFTY", 100.5, 2.0),
        ]
    )
    df.to_csv(p, index=False)
    h = TickDataHandler(p, format="csv", timezone="Asia/Kolkata")
    evs = list(h.stream())
    assert len(evs) == 2
    assert evs[0].is_tick is True
    assert evs[0].bid == pytest.approx(99.9)
    assert evs[0].ask == pytest.approx(100.1)
    assert evs[0].open == evs[0].close == pytest.approx(100.0)


def test_tick_handler_resampled_not_tick(tmp_path: Path) -> None:
    p = tmp_path / "t.csv"
    base = datetime(2024, 1, 2, 9, 15, tzinfo=IST)
    df = pd.DataFrame(
        [
            _tick_row(base, "NIFTY", 100.0, 10.0, bid=99.0, ask=101.0),
            _tick_row(base.replace(second=30), "NIFTY", 105.0, 5.0, bid=104.0, ask=106.0),
        ]
    )
    df.to_csv(p, index=False)
    h = TickDataHandler(p, format="csv", timezone="Asia/Kolkata", resample_rule="1min")
    evs = list(h.stream())
    assert len(evs) == 1
    assert evs[0].is_tick is False
    assert evs[0].open == pytest.approx(100.0)
    assert evs[0].close == pytest.approx(105.0)
    assert evs[0].bid == pytest.approx(104.0)
    assert evs[0].ask == pytest.approx(106.0)


def test_bid_ask_execution_buy_uses_ask() -> None:
    t0 = datetime(2024, 1, 2, 9, 15, 0, tzinfo=IST)
    t1 = datetime(2024, 1, 2, 9, 15, 1, tzinfo=IST)
    sim = ExecutionSimulator(
        slippage_bps=0.0, volume_participation=1.0, fill_reference="last_quote"
    )
    sig = SignalEvent(
        timestamp=t0,
        strategy_id="S",
        symbol="NIFTY",
        direction="LONG",
        strength=1.0,
        quantity=5,
    )
    sim.enqueue_from_signal(sig, timestamp=t0)
    ev = MarketEvent(
        timestamp=t1,
        symbol="NIFTY",
        open=100.0,
        high=100.0,
        low=100.0,
        close=100.0,
        volume=1_000.0,
        bid=99.4,
        ask=100.3,
        is_tick=True,
    )
    batch = sim.process_market_bar(ev)
    assert len(batch.fills) == 1
    assert batch.fills[0].fill_price == pytest.approx(100.3)
    assert batch.fills[0].side is OrderSide.BUY


def test_next_tick_fill_waits_for_later_timestamp() -> None:
    from datetime import timedelta

    t0 = datetime(2024, 1, 2, 9, 15, 0, tzinfo=IST)
    t_same = t0
    t_next = t0 + timedelta(microseconds=500)
    sim = ExecutionSimulator(
        slippage_bps=0.0, volume_participation=1.0, fill_reference="last_quote"
    )
    sig = SignalEvent(
        timestamp=t0,
        strategy_id="S",
        symbol="NIFTY",
        direction="LONG",
        strength=1.0,
        quantity=1,
    )
    sim.enqueue_from_signal(sig, timestamp=t0)
    b0 = sim.process_market_bar(
        MarketEvent(
            timestamp=t_same,
            symbol="NIFTY",
            open=10.0,
            high=10.0,
            low=10.0,
            close=10.0,
            volume=100.0,
            bid=9.9,
            ask=10.1,
            is_tick=True,
        )
    )
    assert b0.fills == []
    b1 = sim.process_market_bar(
        MarketEvent(
            timestamp=t_next,
            symbol="NIFTY",
            open=11.0,
            high=11.0,
            low=11.0,
            close=11.0,
            volume=100.0,
            bid=10.9,
            ask=11.1,
            is_tick=True,
        )
    )
    assert len(b1.fills) == 1
    assert b1.fills[0].fill_price == pytest.approx(11.1)


def test_build_data_handler_tick_csv(tmp_path: Path) -> None:
    p = tmp_path / "ticks.csv"
    df = pd.DataFrame(
        [
            _tick_row(datetime(2024, 1, 2, 9, 15, tzinfo=IST), "NIFTY", 21000.0, 1.0),
        ]
    )
    df.to_csv(p, index=False)
    cfg = BacktestConfig(
        backtest=BacktestRunConfig(
            start_date=date(2024, 1, 1),
            end_date=date(2024, 12, 31),
            initial_capital=100_000.0,
        ),
        data=DataConfig(source="tick_csv", path=p, symbols=["NIFTY"], timezone="Asia/Kolkata"),
        strategy=StrategyConfig(name="BuyAndHold", params={"quantity": 1}),
        execution=ExecutionConfig(),
        market=MarketConfig(),
        logging=LoggingConfig(),
        output=OutputConfig(),
        risk=RiskConfig(),
    )
    dh = build_data_handler(cfg)
    assert isinstance(dh, TickDataHandler)
    assert dh.uses_quote_fills is True
    assert len(list(dh.stream())) == 1


def test_synthetic_spread_when_no_bid_ask() -> None:
    t0 = datetime(2024, 1, 2, 9, 15, 0, tzinfo=IST)
    t1 = datetime(2024, 1, 2, 9, 15, 1, tzinfo=IST)
    sim = ExecutionSimulator(
        slippage_bps=0.0,
        volume_participation=1.0,
        fill_reference="last_quote",
        synthetic_half_spread_bps=10.0,
    )
    sig = SignalEvent(
        timestamp=t0,
        strategy_id="S",
        symbol="X",
        direction="LONG",
        strength=1.0,
        quantity=1,
    )
    sim.enqueue_from_signal(sig, timestamp=t0)
    ev = MarketEvent(
        timestamp=t1,
        symbol="X",
        open=100.0,
        high=100.0,
        low=100.0,
        close=200.0,
        volume=10_000.0,
        is_tick=True,
    )
    batch = sim.process_market_bar(ev)
    assert batch.fills[0].fill_price == pytest.approx(200.2)


def test_resample_invalid_rule_rejected() -> None:
    df = pd.DataFrame(
        [
            _tick_row(datetime(2024, 1, 2, 9, 15, tzinfo=IST), "NIFTY", 100.0, 1.0),
        ]
    )
    with pytest.raises(ValueError, match="rule must be one of"):
        resample_ticks_to_ohlcv(df, "2min")  # type: ignore[arg-type]


def test_parquet_roundtrip(tmp_path: Path) -> None:
    pytest.importorskip("pyarrow")
    p = tmp_path / "ticks.parquet"
    df = pd.DataFrame(
        [
            _tick_row(datetime(2024, 1, 2, 9, 15, tzinfo=IST), "NIFTY", 21000.0, 1.0),
        ]
    )
    df.to_parquet(p, index=False)
    out = load_ticks(p, format="parquet", timezone="Asia/Kolkata")
    assert len(out) == 1
    assert float(out.iloc[0]["last_price"]) == pytest.approx(21000.0)
