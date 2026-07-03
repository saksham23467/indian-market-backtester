"""Smoke tests for the portfolio package."""

from __future__ import annotations

import inspect

import pytest

from backtester.portfolio.base import Portfolio
from backtester.portfolio.portfolio import BasicPortfolio
from backtester.portfolio.position import Position
from backtester.portfolio.risk import RiskLimits, RiskManager


def test_portfolio_is_abstract() -> None:
    assert inspect.isabstract(Portfolio)


def test_basic_portfolio_subclasses_base() -> None:
    assert issubclass(BasicPortfolio, Portfolio)


def test_basic_portfolio_construct() -> None:
    p = BasicPortfolio(initial_capital=1_000_000.0)
    assert p.cash == 1_000_000.0
    assert p.initial_capital == 1_000_000.0
    assert p.positions == {}


def test_basic_portfolio_rejects_non_positive_capital() -> None:
    with pytest.raises(ValueError):
        BasicPortfolio(initial_capital=0.0)
    with pytest.raises(ValueError):
        BasicPortfolio(initial_capital=-1.0)


def test_position_construct() -> None:
    pos = Position(symbol="RELIANCE")
    assert pos.is_flat
    assert not pos.is_long
    assert not pos.is_short


def test_risk_manager_defaults() -> None:
    rm = RiskManager()
    assert isinstance(rm.limits, RiskLimits)
    assert rm.tripped is False
