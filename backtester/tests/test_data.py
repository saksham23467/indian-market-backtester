"""Tests for the data package: handlers, validation, synthetic generator."""

from __future__ import annotations

import inspect
from abc import ABC
from datetime import date, datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd
import pytest

from backtester.core.data_handler import DataHandler
from backtester.core.events import EventType, MarketEvent
from backtester.data.csv_handler import (
    OPTIONAL_COLUMNS,
    REQUIRED_COLUMNS,
    CSVDataHandler,
)
from backtester.data.exceptions import (
    DataValidationError,
    EmptyDatasetError,
    MissingColumnsError,
)
from backtester.data.nse_handler import NSEDataHandler
from backtester.data.symbols import (
    BSE_SUFFIX,
    FNO_LOT_SIZES,
    INDEX_SYMBOLS,
    NSE_SUFFIX,
)
from backtester.data.synthetic import (
    DEFAULT_NIFTY_BASKET,
    SymbolSpec,
    generate_synthetic_ohlcv,
    trading_days_between,
)

IST = ZoneInfo("Asia/Kolkata")


# ---------------------------------------------------------------------------
# ABC + symbols module sanity (kept from skeleton)
# ---------------------------------------------------------------------------


class TestDataHandlerABC:
    def test_data_handler_is_abstract(self) -> None:
        assert inspect.isabstract(DataHandler)
        assert issubclass(DataHandler, ABC)

    def test_handlers_subclass_base(self) -> None:
        assert issubclass(CSVDataHandler, DataHandler)
        assert issubclass(NSEDataHandler, DataHandler)

    def test_cannot_instantiate_abstract_handler(self) -> None:
        with pytest.raises(TypeError):
            DataHandler()  # type: ignore[abstract]


class TestSymbolsModule:
    def test_indian_market_constants(self) -> None:
        assert NSE_SUFFIX == ".NS"
        assert BSE_SUFFIX == ".BO"
        assert "NIFTY" in INDEX_SYMBOLS
        assert "BANKNIFTY" in INDEX_SYMBOLS

    def test_fno_lot_sizes_populated(self) -> None:
        assert FNO_LOT_SIZES, "FNO_LOT_SIZES placeholder must contain entries"
        assert all(isinstance(v, int) and v > 0 for v in FNO_LOT_SIZES.values())


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _write_csv(tmp_path: Path, frame: pd.DataFrame, name: str = "data.csv") -> Path:
    path = tmp_path / name
    frame.to_csv(path, index=False)
    return path


def _good_frame() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "timestamp": [
                "2024-01-02 09:15:00",
                "2024-01-02 09:15:00",
                "2024-01-02 09:30:00",
                "2024-01-02 09:30:00",
                "2024-01-03 09:15:00",
                "2024-01-03 09:15:00",
            ],
            "symbol": ["RELIANCE", "TCS", "RELIANCE", "TCS", "RELIANCE", "TCS"],
            "open": [2500.0, 3500.0, 2510.0, 3505.0, 2520.0, 3510.0],
            "high": [2515.0, 3510.0, 2520.0, 3515.0, 2530.0, 3520.0],
            "low": [2495.0, 3495.0, 2505.0, 3500.0, 2515.0, 3505.0],
            "close": [2510.0, 3505.0, 2515.0, 3510.0, 2525.0, 3515.0],
            "volume": [100_000, 50_000, 120_000, 60_000, 110_000, 55_000],
        }
    )


# ---------------------------------------------------------------------------
# Schema constants
# ---------------------------------------------------------------------------


def test_required_and_optional_columns_declared() -> None:
    assert set(REQUIRED_COLUMNS) == {
        "timestamp",
        "symbol",
        "open",
        "high",
        "low",
        "close",
        "volume",
    }
    assert "oi" in OPTIONAL_COLUMNS


# ---------------------------------------------------------------------------
# CSV loading
# ---------------------------------------------------------------------------


class TestCSVLoading:
    def test_loads_basic_csv(self, tmp_path: Path) -> None:
        path = _write_csv(tmp_path, _good_frame())
        h = CSVDataHandler(path=path)
        assert len(h) == 6
        assert h.symbols == ("RELIANCE", "TCS")
        assert h.path == path

    def test_loads_subset_of_symbols(self, tmp_path: Path) -> None:
        path = _write_csv(tmp_path, _good_frame())
        h = CSVDataHandler(path=path, symbols=["RELIANCE"])
        assert h.symbols == ("RELIANCE",)
        assert len(h) == 3

    def test_uppercases_requested_symbols(self, tmp_path: Path) -> None:
        path = _write_csv(tmp_path, _good_frame())
        h = CSVDataHandler(path=path, symbols=["reliance"])
        assert h.symbols == ("RELIANCE",)

    def test_unknown_symbol_raises(self, tmp_path: Path) -> None:
        path = _write_csv(tmp_path, _good_frame())
        with pytest.raises(DataValidationError, match="not found"):
            CSVDataHandler(path=path, symbols=["NOPE"])

    def test_missing_file_raises(self, tmp_path: Path) -> None:
        with pytest.raises(FileNotFoundError):
            CSVDataHandler(path=tmp_path / "nope.csv")

    def test_empty_csv_raises(self, tmp_path: Path) -> None:
        path = tmp_path / "empty.csv"
        path.write_text("")
        with pytest.raises(EmptyDatasetError):
            CSVDataHandler(path=path)

    def test_optional_oi_column_loaded(self, tmp_path: Path) -> None:
        df = _good_frame()
        df["oi"] = [1_000_000, 800_000, 1_010_000, 805_000, 1_020_000, 810_000]
        path = _write_csv(tmp_path, df)
        h = CSVDataHandler(path=path)
        ev = next(iter(h.stream()))
        assert ev.open_interest is not None
        assert ev.open_interest > 0

    def test_oi_absent_yields_none(self, tmp_path: Path) -> None:
        path = _write_csv(tmp_path, _good_frame())
        h = CSVDataHandler(path=path)
        ev = next(iter(h.stream()))
        assert ev.open_interest is None

    def test_case_insensitive_columns(self, tmp_path: Path) -> None:
        df = _good_frame().rename(columns={c: c.upper() for c in _good_frame().columns})
        path = _write_csv(tmp_path, df)
        h = CSVDataHandler(path=path)
        assert len(h) == 6


# ---------------------------------------------------------------------------
# Missing column validation
# ---------------------------------------------------------------------------


class TestColumnValidation:
    @pytest.mark.parametrize(
        "drop", ["timestamp", "symbol", "open", "high", "low", "close", "volume"]
    )
    def test_missing_required_column(self, tmp_path: Path, drop: str) -> None:
        df = _good_frame().drop(columns=[drop])
        path = _write_csv(tmp_path, df)
        with pytest.raises(MissingColumnsError) as excinfo:
            CSVDataHandler(path=path)
        assert drop in excinfo.value.missing

    def test_missing_columns_error_lists_all_missing(self, tmp_path: Path) -> None:
        df = _good_frame().drop(columns=["high", "low"])
        path = _write_csv(tmp_path, df)
        with pytest.raises(MissingColumnsError) as excinfo:
            CSVDataHandler(path=path)
        assert set(excinfo.value.missing) == {"high", "low"}
        assert "available" in str(excinfo.value)

    def test_non_numeric_price_rejected(self, tmp_path: Path) -> None:
        path = tmp_path / "bad_price.csv"
        path.write_text(
            "timestamp,symbol,open,high,low,close,volume\n"
            "2024-01-02 09:15:00,RELIANCE,2500,2515,2495,not-a-number,100000\n"
        )
        with pytest.raises(DataValidationError, match="non-numeric"):
            CSVDataHandler(path=path)

    def test_non_positive_price_rejected(self, tmp_path: Path) -> None:
        df = _good_frame()
        df.loc[0, "low"] = 0.0
        path = _write_csv(tmp_path, df)
        with pytest.raises(DataValidationError, match="non-positive"):
            CSVDataHandler(path=path)

    def test_high_below_low_rejected(self, tmp_path: Path) -> None:
        df = _good_frame()
        df.loc[0, "high"] = 1.0
        df.loc[0, "low"] = 100.0
        path = _write_csv(tmp_path, df)
        with pytest.raises(DataValidationError, match="high < low"):
            CSVDataHandler(path=path)

    def test_negative_volume_rejected(self, tmp_path: Path) -> None:
        df = _good_frame()
        df.loc[0, "volume"] = -1
        path = _write_csv(tmp_path, df)
        with pytest.raises(DataValidationError, match="non-negative"):
            CSVDataHandler(path=path)


# ---------------------------------------------------------------------------
# Timestamp parsing
# ---------------------------------------------------------------------------


class TestTimestampParsing:
    def test_naive_timestamps_localised_to_ist(self, tmp_path: Path) -> None:
        path = _write_csv(tmp_path, _good_frame())
        h = CSVDataHandler(path=path)
        ev = next(iter(h.stream()))
        assert ev.timestamp.tzinfo is not None
        assert str(ev.timestamp.tzinfo).endswith("Asia/Kolkata")
        assert ev.timestamp.utcoffset() is not None
        off = ev.timestamp.utcoffset()
        assert off is not None
        assert off.total_seconds() == 5.5 * 3600

    def test_explicit_utc_converted_to_ist(self, tmp_path: Path) -> None:
        df = _good_frame()
        df["timestamp"] = [
            "2024-01-02T03:45:00+00:00",
            "2024-01-02T03:45:00+00:00",
            "2024-01-02T04:00:00+00:00",
            "2024-01-02T04:00:00+00:00",
            "2024-01-03T03:45:00+00:00",
            "2024-01-03T03:45:00+00:00",
        ]
        path = _write_csv(tmp_path, df)
        h = CSVDataHandler(path=path)
        ev = next(iter(h.stream()))
        assert ev.timestamp.hour == 9
        assert ev.timestamp.minute == 15

    def test_invalid_timestamp_rejected(self, tmp_path: Path) -> None:
        path = tmp_path / "bad_ts.csv"
        path.write_text(
            "timestamp,symbol,open,high,low,close,volume\n"
            "not-a-date,RELIANCE,2500,2515,2495,2510,100000\n"
        )
        with pytest.raises(DataValidationError, match="parse timestamps"):
            CSVDataHandler(path=path)

    def test_custom_timezone(self, tmp_path: Path) -> None:
        path = _write_csv(tmp_path, _good_frame())
        h = CSVDataHandler(path=path, timezone="UTC")
        ev = next(iter(h.stream()))
        off = ev.timestamp.utcoffset()
        assert off is not None
        assert off.total_seconds() == 0


# ---------------------------------------------------------------------------
# Multi-symbol streaming + MarketEvent generation
# ---------------------------------------------------------------------------


class TestStreaming:
    def test_stream_yields_market_events(self, tmp_path: Path) -> None:
        path = _write_csv(tmp_path, _good_frame())
        h = CSVDataHandler(path=path)
        events = list(h.stream())
        assert len(events) == 6
        assert all(isinstance(e, MarketEvent) for e in events)
        assert all(e.event_type is EventType.MARKET for e in events)

    def test_stream_chronological_order(self, tmp_path: Path) -> None:
        df = _good_frame().sample(frac=1.0, random_state=0).reset_index(drop=True)
        path = _write_csv(tmp_path, df)
        h = CSVDataHandler(path=path)
        events = list(h.stream())
        timestamps = [e.timestamp for e in events]
        assert timestamps == sorted(timestamps)

    def test_stream_preserves_ohlcv_values(self, tmp_path: Path) -> None:
        path = _write_csv(tmp_path, _good_frame())
        h = CSVDataHandler(path=path)
        events = list(h.stream())
        rel = [e for e in events if e.symbol == "RELIANCE"]
        assert rel[0].open == pytest.approx(2500.0)
        assert rel[0].high == pytest.approx(2515.0)
        assert rel[0].low == pytest.approx(2495.0)
        assert rel[0].close == pytest.approx(2510.0)
        assert rel[0].volume == pytest.approx(100_000.0)

    def test_multi_symbol_interleaved(self, tmp_path: Path) -> None:
        path = _write_csv(tmp_path, _good_frame())
        h = CSVDataHandler(path=path)
        per_symbol: dict[str, int] = {}
        for ev in h.stream():
            per_symbol[ev.symbol] = per_symbol.get(ev.symbol, 0) + 1
        assert per_symbol == {"RELIANCE": 3, "TCS": 3}

    def test_has_more_progresses(self, tmp_path: Path) -> None:
        path = _write_csv(tmp_path, _good_frame())
        h = CSVDataHandler(path=path)
        assert h.has_more() is True
        gen = h.stream()
        next(gen)
        assert h.has_more() is True
        for _ in gen:
            pass
        assert h.has_more() is False

    def test_latest_bar_tracks_stream(self, tmp_path: Path) -> None:
        path = _write_csv(tmp_path, _good_frame())
        h = CSVDataHandler(path=path)
        assert h.latest_bar("RELIANCE") is None
        gen = h.stream()
        next(gen)
        next(gen)
        assert h.latest_bar("RELIANCE") is not None
        assert h.latest_bar("TCS") is not None

    def test_latest_bars_returns_n(self, tmp_path: Path) -> None:
        path = _write_csv(tmp_path, _good_frame())
        h = CSVDataHandler(path=path)
        for _ in h.stream():
            pass
        bars = list(h.latest_bars("RELIANCE", n=2))
        assert len(bars) == 2
        assert all(b.symbol == "RELIANCE" for b in bars)
        assert bars[0].timestamp <= bars[1].timestamp

    def test_latest_bars_n_must_be_positive(self, tmp_path: Path) -> None:
        path = _write_csv(tmp_path, _good_frame())
        h = CSVDataHandler(path=path)
        with pytest.raises(ValueError):
            list(h.latest_bars("RELIANCE", n=0))

    def test_reset_replays_stream(self, tmp_path: Path) -> None:
        path = _write_csv(tmp_path, _good_frame())
        h = CSVDataHandler(path=path)
        first_run = [(e.timestamp, e.symbol) for e in h.stream()]
        h.reset()
        second_run = [(e.timestamp, e.symbol) for e in h.stream()]
        assert first_run == second_run


# ---------------------------------------------------------------------------
# Synthetic data generator
# ---------------------------------------------------------------------------


class TestSyntheticGenerator:
    def test_default_basket_is_nifty_majors(self) -> None:
        names = {s.symbol for s in DEFAULT_NIFTY_BASKET}
        assert {"RELIANCE", "TCS", "INFY", "HDFCBANK", "ICICIBANK"} <= names

    def test_trading_days_skip_weekends(self) -> None:
        days = trading_days_between(date(2024, 1, 1), date(2024, 1, 7))
        weekdays = {d.weekday() for d in days}
        assert weekdays.issubset({0, 1, 2, 3, 4})

    def test_trading_days_skip_holidays(self) -> None:
        days = trading_days_between(date(2024, 1, 25), date(2024, 1, 27))
        assert date(2024, 1, 26) not in days  # Republic Day

    def test_trading_days_inclusive(self) -> None:
        days = trading_days_between(date(2024, 1, 2), date(2024, 1, 2))
        assert days == [date(2024, 1, 2)]

    def test_trading_days_rejects_inverted_range(self) -> None:
        with pytest.raises(ValueError):
            trading_days_between(date(2024, 1, 5), date(2024, 1, 1))

    def test_synthetic_returns_dataframe(self) -> None:
        df = generate_synthetic_ohlcv(start=date(2024, 1, 1), end=date(2024, 1, 5))
        assert isinstance(df, pd.DataFrame)
        for col in ("timestamp", "symbol", "open", "high", "low", "close", "volume"):
            assert col in df.columns

    def test_synthetic_timestamps_are_ist(self) -> None:
        df = generate_synthetic_ohlcv(start=date(2024, 1, 2), end=date(2024, 1, 3))
        assert str(df["timestamp"].dt.tz).endswith("Asia/Kolkata")

    def test_synthetic_is_deterministic(self) -> None:
        a = generate_synthetic_ohlcv(start=date(2024, 1, 1), end=date(2024, 1, 5), seed=7)
        b = generate_synthetic_ohlcv(start=date(2024, 1, 1), end=date(2024, 1, 5), seed=7)
        pd.testing.assert_frame_equal(a, b)

    def test_synthetic_seed_changes_output(self) -> None:
        a = generate_synthetic_ohlcv(start=date(2024, 1, 1), end=date(2024, 1, 5), seed=1)
        b = generate_synthetic_ohlcv(start=date(2024, 1, 1), end=date(2024, 1, 5), seed=2)
        assert not a.equals(b)

    def test_synthetic_custom_symbols(self) -> None:
        spec = SymbolSpec("CUSTOM", start_price=100.0, annual_drift=0.0, annual_vol=0.1)
        df = generate_synthetic_ohlcv(start=date(2024, 1, 2), end=date(2024, 1, 3), symbols=[spec])
        assert sorted(df["symbol"].unique()) == ["CUSTOM"]

    def test_synthetic_intraday_bars(self) -> None:
        df = generate_synthetic_ohlcv(
            start=date(2024, 1, 2),
            end=date(2024, 1, 2),
            bar_interval="15min",
            symbols=["RELIANCE"],
        )
        assert len(df) > 1
        unique_ts = df["timestamp"].drop_duplicates().sort_values().reset_index(drop=True)
        delta = (unique_ts.iloc[1] - unique_ts.iloc[0]).total_seconds() / 60
        assert delta == pytest.approx(15.0)

    def test_synthetic_oi_emitted_for_fno_specs(self) -> None:
        spec = SymbolSpec("NIFTYFUT", start_price=22000.0, has_open_interest=True)
        df = generate_synthetic_ohlcv(start=date(2024, 1, 2), end=date(2024, 1, 5), symbols=[spec])
        assert "oi" in df.columns
        assert (df["oi"] > 0).all()

    def test_synthetic_handler_fallback(self) -> None:
        h = CSVDataHandler()
        assert h.path is None
        assert len(h) > 0
        events = list(h.stream())
        assert all(isinstance(e, MarketEvent) for e in events)
        assert {e.symbol for e in events} == set(h.symbols)

    def test_synthetic_handler_respects_symbol_filter(self) -> None:
        h = CSVDataHandler(symbols=["RELIANCE"])
        assert h.symbols == ("RELIANCE",)
        for e in h.stream():
            assert e.symbol == "RELIANCE"

    def test_synthetic_prices_are_positive_and_consistent(self) -> None:
        h = CSVDataHandler(synthetic_seed=0)
        for ev in h.stream():
            assert ev.open > 0
            assert ev.close > 0
            assert ev.low > 0
            assert ev.high >= ev.low
            assert ev.volume >= 0


# ---------------------------------------------------------------------------
# MarketEvent shape
# ---------------------------------------------------------------------------


class TestMarketEventGeneration:
    def test_event_has_all_required_fields(self, tmp_path: Path) -> None:
        path = _write_csv(tmp_path, _good_frame())
        h = CSVDataHandler(path=path)
        ev = next(iter(h.stream()))
        assert isinstance(ev, MarketEvent)
        assert isinstance(ev.timestamp, datetime)
        assert isinstance(ev.symbol, str)
        for attr in ("open", "high", "low", "close", "volume"):
            assert isinstance(getattr(ev, attr), float)

    def test_event_open_interest_typing(self, tmp_path: Path) -> None:
        df = _good_frame()
        df["oi"] = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]
        path = _write_csv(tmp_path, df)
        h = CSVDataHandler(path=path)
        for ev in h.stream():
            assert isinstance(ev.open_interest, float)

    def test_events_are_immutable(self, tmp_path: Path) -> None:
        from dataclasses import FrozenInstanceError

        path = _write_csv(tmp_path, _good_frame())
        h = CSVDataHandler(path=path)
        ev = next(iter(h.stream()))
        with pytest.raises(FrozenInstanceError):
            ev.symbol = "OTHER"  # type: ignore[misc]
