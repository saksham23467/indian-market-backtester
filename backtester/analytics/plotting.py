"""Matplotlib-based plots for backtest output.

``matplotlib`` is imported lazily inside each function so headless environments
can still import the package without selecting a GUI backend first.
"""

from __future__ import annotations

import logging
from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING

from . import metrics

if TYPE_CHECKING:
    from matplotlib.axes import Axes

logger = logging.getLogger(__name__)

__all__ = ["plot_drawdown", "plot_equity_curve", "save_figure"]


def _ensure_agg() -> None:
    import matplotlib

    matplotlib.use("Agg")


def plot_equity_curve(
    timestamps: Sequence[object],
    equity: Sequence[float],
    *,
    title: str = "Equity Curve",
    ax: Axes | None = None,
) -> Axes:
    """Plot equity (INR) versus time."""
    _ensure_agg()
    import matplotlib.pyplot as plt

    if ax is None:
        _, ax = plt.subplots(figsize=(10, 4))
    ax.plot(timestamps, equity, color="#1f77b4", linewidth=1.2)
    ax.set_title(title)
    ax.set_ylabel("Equity (INR)")
    ax.grid(True, alpha=0.3)
    ax.figure.autofmt_xdate()
    return ax


def plot_drawdown(
    timestamps: Sequence[object],
    equity: Sequence[float],
    *,
    title: str = "Drawdown",
    ax: Axes | None = None,
) -> Axes:
    """Plot **underwater** equity (non-positive fraction of peak, i.e. ≤ 0)."""
    _ensure_agg()
    import matplotlib.pyplot as plt

    dd = metrics.max_drawdown_series(equity)
    underwater = [-d for d in dd]
    if ax is None:
        _, ax = plt.subplots(figsize=(10, 3))
    ax.fill_between(timestamps, underwater, 0.0, color="#d62728", alpha=0.35, linewidth=0)
    ax.plot(timestamps, underwater, color="#a50f15", linewidth=1.0)
    ax.set_title(title)
    ax.set_ylabel("Drawdown")
    ax.set_ylim(top=0.05)
    ax.grid(True, alpha=0.3)
    ax.figure.autofmt_xdate()
    return ax


def save_figure(ax: Axes, path: str | Path, *, dpi: int = 150) -> Path:
    """Save the figure containing ``ax`` to ``path``."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    ax.figure.savefig(path, dpi=dpi, bbox_inches="tight")
    return path
