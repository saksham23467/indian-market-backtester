"""Write CSV / JSON / HTML artefacts from a completed portfolio run."""

from __future__ import annotations

import base64
import csv
import json
import logging
from datetime import UTC, datetime
from io import BytesIO
from pathlib import Path
from typing import Any

from backtester.portfolio.base import Portfolio

from . import plotting
from .formatting import flatten_nested_mapping
from .performance import PerformanceReport

logger = logging.getLogger(__name__)

__all__ = ["export_backtest_analytics"]


def export_backtest_analytics(
    portfolio: Portfolio,
    output_dir: str | Path,
    *,
    periods_per_year: int | None = None,
    risk_free_rate: float = 0.0,
    title: str = "Backtest report",
    write_charts: bool = True,
) -> Path:
    """Persist trades, orders, fills, equity curve, metrics, plots, and HTML report.

    Parameters
    ----------
    portfolio :
        Typically a :class:`~backtester.portfolio.manager.PortfolioManager` with
        ``trade_history``, ``order_history``, ``fill_history``, and ``equity_curve``.
    output_dir :
        Directory created if missing.
    periods_per_year :
        Passed to :class:`PerformanceReport` (default: 252).
    write_charts :
        When ``False``, skip matplotlib (PNG files and embedded chart images in HTML).
        Metrics table and ``metrics.json`` are still written — useful for CI / headless
        runs where importing ``matplotlib`` may pull in a broken ``numpy`` build.
    """
    from . import metrics

    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    ppy = periods_per_year if periods_per_year is not None else metrics.TRADING_DAYS_PER_YEAR

    report = PerformanceReport.from_portfolio(
        portfolio,
        periods_per_year=ppy,
        risk_free_rate=risk_free_rate,
    )

    _write_trades_csv(out / "trades.csv", portfolio)
    _write_orders_csv(out / "orders.csv", portfolio)
    _write_fills_csv(out / "fills.csv", portfolio)
    _write_equity_curve_csv(out / "equity_curve.csv", portfolio)

    metrics_path = out / "metrics.json"
    with metrics_path.open("w", encoding="utf-8") as f:
        json.dump(report.to_dict(), f, indent=2, allow_nan=False)

    if write_charts:
        _write_report_html(
            out / "report.html",
            portfolio=portfolio,
            report=report,
            title=title,
            equity_png=out / "equity_curve.png",
            drawdown_png=out / "drawdown.png",
        )
    else:
        _write_report_html_tables_only(out / "report.html", report=report, title=title)

    logger.info("Analytics written to %s", out.resolve())
    return out


def _write_trades_csv(path: Path, portfolio: Portfolio) -> None:
    trades = getattr(portfolio, "trade_history", None) or []
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "timestamp",
                "symbol",
                "quantity",
                "side",
                "price",
                "realized_pnl",
                "commission",
                "slippage",
            ]
        )
        for t in trades:
            w.writerow(
                [
                    t.timestamp.isoformat(),
                    t.symbol,
                    t.quantity,
                    t.side.value if hasattr(t.side, "value") else str(t.side),
                    f"{t.price:.6f}",
                    f"{t.realized_pnl:.6f}",
                    f"{t.commission:.6f}",
                    f"{t.slippage:.6f}",
                ]
            )


def _write_orders_csv(path: Path, portfolio: Portfolio) -> None:
    orders = getattr(portfolio, "order_history", None) or []
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "timestamp",
                "symbol",
                "order_type",
                "side",
                "quantity",
                "limit_price",
                "stop_price",
            ]
        )
        for o in orders:
            w.writerow(
                [
                    o.timestamp.isoformat(),
                    o.symbol,
                    o.order_type.value if hasattr(o.order_type, "value") else str(o.order_type),
                    o.side.value if hasattr(o.side, "value") else str(o.side),
                    o.quantity,
                    "" if o.limit_price is None else f"{o.limit_price:.6f}",
                    "" if o.stop_price is None else f"{o.stop_price:.6f}",
                ]
            )


def _write_fills_csv(path: Path, portfolio: Portfolio) -> None:
    fills = getattr(portfolio, "fill_history", None) or []
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "timestamp",
                "symbol",
                "side",
                "quantity",
                "fill_price",
                "commission",
                "slippage",
                "exchange",
            ]
        )
        for fl in fills:
            w.writerow(
                [
                    fl.timestamp.isoformat(),
                    fl.symbol,
                    fl.side.value if hasattr(fl.side, "value") else str(fl.side),
                    fl.quantity,
                    f"{fl.fill_price:.6f}",
                    f"{fl.commission:.6f}",
                    f"{fl.slippage:.6f}",
                    fl.exchange,
                ]
            )


def _write_equity_curve_csv(path: Path, portfolio: Portfolio) -> None:
    curve = getattr(portfolio, "equity_curve", None) or []
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["timestamp", "equity"])
        for ts, eq in curve:
            w.writerow([ts.isoformat(), f"{eq:.6f}"])


def _figure_to_base64_png(fig: Any) -> str:
    buf = BytesIO()
    fig.savefig(buf, format="png", dpi=120, bbox_inches="tight")
    buf.seek(0)
    return base64.b64encode(buf.read()).decode("ascii")


def _write_report_html_tables_only(path: Path, *, report: PerformanceReport, title: str) -> None:
    rows = "".join(
        f"<tr><td>{_html_escape(k)}</td><td class='num'>{_format_metric_value(v)}</td></tr>"
        for k, v in flatten_nested_mapping(report.to_dict()).items()
    )
    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8"/>
  <title>{_html_escape(title)}</title>
  <style>
    body {{ font-family: system-ui, sans-serif; margin: 2rem; max-width: 960px; }}
    h1 {{ font-size: 1.4rem; }}
    table {{ border-collapse: collapse; width: 100%; margin: 1rem 0; }}
    th, td {{ border: 1px solid #ccc; padding: 0.4rem 0.6rem; text-align: left; }}
    th {{ background: #f4f4f4; }}
    td.num {{ text-align: right; font-variant-numeric: tabular-nums; }}
  </style>
</head>
<body>
  <h1>{_html_escape(title)}</h1>
  <p><em>Charts omitted (write_charts=False).</em></p>
  <h2>Metrics</h2>
  <table>
    <thead><tr><th>Metric</th><th>Value</th></tr></thead>
    <tbody>{rows}</tbody>
  </table>
</body>
</html>
"""
    path.write_text(html, encoding="utf-8")


def _write_report_html(
    path: Path,
    *,
    portfolio: Portfolio,
    report: PerformanceReport,
    title: str,
    equity_png: Path,
    drawdown_png: Path,
) -> None:
    import matplotlib.pyplot as plt

    curve = getattr(portfolio, "equity_curve", None) or []
    if curve:
        ts = [t for t, _ in curve]
        eq = [float(e) for _, e in curve]
    else:
        ic = float(getattr(portfolio, "initial_capital", 0.0) or 0.0)
        ts = [datetime(2000, 1, 1, tzinfo=UTC)]
        eq = [ic]

    ax1 = plotting.plot_equity_curve(ts, eq, title="Equity curve")
    plotting.save_figure(ax1, equity_png)
    eq_b64 = _figure_to_base64_png(ax1.figure)
    plt.close(ax1.figure)

    ax2 = plotting.plot_drawdown(ts, eq, title="Drawdown")
    plotting.save_figure(ax2, drawdown_png)
    dd_b64 = _figure_to_base64_png(ax2.figure)
    plt.close(ax2.figure)

    rows = "".join(
        f"<tr><td>{_html_escape(k)}</td><td class='num'>{_format_metric_value(v)}</td></tr>"
        for k, v in flatten_nested_mapping(report.to_dict()).items()
    )

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8"/>
  <title>{_html_escape(title)}</title>
  <style>
    body {{ font-family: system-ui, sans-serif; margin: 2rem; max-width: 960px; }}
    h1 {{ font-size: 1.4rem; }}
    table {{ border-collapse: collapse; width: 100%; margin: 1rem 0; }}
    th, td {{ border: 1px solid #ccc; padding: 0.4rem 0.6rem; text-align: left; }}
    th {{ background: #f4f4f4; }}
    td.num {{ text-align: right; font-variant-numeric: tabular-nums; }}
    .plots img {{ max-width: 100%; height: auto; margin: 1rem 0; border: 1px solid #ddd; }}
  </style>
</head>
<body>
  <h1>{_html_escape(title)}</h1>
  <section class="plots">
    <h2>Equity curve</h2>
    <img alt="Equity curve" src="data:image/png;base64,{eq_b64}"/>
    <h2>Drawdown</h2>
    <img alt="Drawdown" src="data:image/png;base64,{dd_b64}"/>
  </section>
  <h2>Metrics</h2>
  <table>
    <thead><tr><th>Metric</th><th>Value</th></tr></thead>
    <tbody>{rows}</tbody>
  </table>
</body>
</html>
"""
    path.write_text(html, encoding="utf-8")


def _html_escape(s: str) -> str:
    return s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;").replace('"', "&quot;")


def _format_metric_value(v: Any) -> str:
    if v is None:
        return "—"
    if isinstance(v, float):
        if abs(v) >= 0.25 and abs(v) <= 4.0 and v not in (0.0, 1.0, -1.0):
            return f"{v:.4f}"
        if abs(v) < 0.25:
            return f"{v:.6f}"
        return f"{v:,.4f}"
    if isinstance(v, dict):
        return json.dumps(v)
    return str(v)
