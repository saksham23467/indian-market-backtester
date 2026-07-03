"""Streamlit UI for browsing artefacts under a backtest ``output`` directory.

Run from the repository root::

    streamlit run dashboard/app.py

Expects files written by :func:`backtester.analytics.export.export_backtest_analytics`
(``equity_curve.csv``, ``metrics.json``, ``trades.csv``, ``orders.csv``, ``fills.csv``).
Optional: copy the run YAML into the output folder as ``run_config.yaml`` (or
``config.yaml``) to show strategy settings here.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import pandas as pd
import streamlit as st

from backtester.analytics.formatting import flatten_nested_mapping
from backtester.analytics.metrics import max_drawdown_series

_DEFAULT_RUN = os.environ.get("DASHBOARD_RUN_DIR", "runs/latest")
_REPO_ROOT = Path(__file__).resolve().parent.parent


def _default_run_path() -> str:
    p = (_REPO_ROOT / _DEFAULT_RUN).resolve()
    return str(p) if p.exists() else str((_REPO_ROOT / "runs" / "latest").resolve())


def _load_equity(run_dir: Path) -> pd.DataFrame | None:
    path = run_dir / "equity_curve.csv"
    if not path.is_file():
        return None
    df = pd.read_csv(path)
    if df.empty:
        return df
    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True, errors="coerce")
    df = df.dropna(subset=["timestamp"])
    return df


def _load_metrics(run_dir: Path) -> dict[str, Any] | None:
    path = run_dir / "metrics.json"
    if not path.is_file():
        return None
    with path.open(encoding="utf-8") as f:
        return json.load(f)


def _load_csv(run_dir: Path, name: str) -> pd.DataFrame | None:
    path = run_dir / name
    if not path.is_file():
        return None
    return pd.read_csv(path)


def _monthly_returns(equity_df: pd.DataFrame) -> pd.DataFrame:
    s = equity_df.sort_values("timestamp").set_index("timestamp")["equity"]
    month_end = s.resample("ME").last()
    ret = month_end.pct_change().dropna()
    out = ret.reset_index()
    out.columns = ["month_end", "monthly_return"]
    out["return_pct"] = out["monthly_return"] * 100.0
    return out


def _find_run_config(run_dir: Path) -> Path | None:
    for name in (
        "run_config.yaml",
        "run_config.yml",
        "config.yaml",
        "config.yml",
        "backtest_config.yaml",
    ):
        p = run_dir / name
        if p.is_file():
            return p
    return None


def main() -> None:
    st.set_page_config(page_title="Backtest results", layout="wide")
    st.title("Backtest results")
    st.caption(
        "Reads a single run folder (same layout as `output.directory` from your backtest YAML)."
    )

    st.sidebar.header("Paths")
    run_path = st.sidebar.text_input(
        "Run / output directory",
        value=_default_run_path(),
        help="Folder containing equity_curve.csv, metrics.json, trades.csv, …",
    )
    optional_config = st.sidebar.text_input(
        "Optional: path to strategy YAML",
        value="",
        help="If no config file sits inside the run folder, paste the path to the YAML you used.",
    )
    run_dir = Path(run_path).expanduser().resolve()
    st.sidebar.markdown(f"**Resolved:** `{run_dir}`")

    if not run_dir.is_dir():
        st.error(
            "Directory does not exist. Run a backtest first, e.g. `python -m backtester run --config config/sample_sma.yaml`."
        )
        st.stop()

    equity_df = _load_equity(run_dir)
    metrics_raw = _load_metrics(run_dir)
    trades_df = _load_csv(run_dir, "trades.csv")
    orders_df = _load_csv(run_dir, "orders.csv")
    fills_df = _load_csv(run_dir, "fills.csv")

    report_html = run_dir / "report.html"
    if report_html.is_file():
        st.sidebar.caption(f"Static report: `{report_html}`")

    tab_overview, tab_trades, tab_orders, tab_config = st.tabs(
        ["Overview", "Trades", "Orders & fills", "Strategy config"]
    )

    with tab_overview:
        if equity_df is None or equity_df.empty:
            st.warning("No `equity_curve.csv` found (or empty).")
        else:
            c1, c2 = st.columns(2)
            with c1:
                st.subheader("Equity curve")
                st.line_chart(
                    equity_df[["timestamp", "equity"]], x="timestamp", y="equity", height=320
                )
            with c2:
                st.subheader("Drawdown")
                eq_vals = equity_df["equity"].astype(float).tolist()
                dd = max_drawdown_series(eq_vals)
                dd_df = pd.DataFrame(
                    {
                        "timestamp": equity_df["timestamp"].values,
                        "drawdown_pct": [100.0 * x for x in dd],
                    }
                )
                st.area_chart(dd_df, x="timestamp", y="drawdown_pct", height=320)
                st.caption("% below running peak (from equity series).")

            st.subheader("Metrics")
            if metrics_raw is None:
                st.info("No `metrics.json` in this folder.")
            else:
                flat = flatten_nested_mapping(metrics_raw)
                mdf = pd.DataFrame([{"metric": k, "value": v} for k, v in sorted(flat.items())])
                st.dataframe(mdf, use_container_width=True, hide_index=True)

            st.subheader("Monthly returns")
            try:
                mret = _monthly_returns(equity_df)
                if mret.empty:
                    st.info("Not enough history for monthly returns.")
                else:
                    show = mret.assign(formatted=mret["return_pct"].map(lambda x: f"{x:.2f}%"))
                    st.dataframe(
                        show[["month_end", "formatted"]].rename(columns={"formatted": "return"}),
                        use_container_width=True,
                        hide_index=True,
                    )
                    st.line_chart(mret, x="month_end", y="return_pct", height=240)
            except Exception as exc:  # pragma: no cover
                st.warning(f"Could not compute monthly returns: {exc}")

    with tab_trades:
        if trades_df is None or trades_df.empty:
            st.info("No `trades.csv` (or empty).")
        else:
            st.dataframe(trades_df, use_container_width=True, height=420)

    with tab_orders:
        o1, o2 = st.columns(2)
        with o1:
            st.subheader("Orders")
            if orders_df is None or orders_df.empty:
                st.caption("No `orders.csv`.")
            else:
                st.dataframe(orders_df, use_container_width=True, height=380)
        with o2:
            st.subheader("Fills")
            if fills_df is None or fills_df.empty:
                st.caption("No `fills.csv`.")
            else:
                st.dataframe(fills_df, use_container_width=True, height=380)

    with tab_config:
        cfg_path = _find_run_config(run_dir)
        if cfg_path is not None:
            st.success(f"Found `{cfg_path.name}` in the run folder.")
            st.code(cfg_path.read_text(encoding="utf-8"), language="yaml")
        elif optional_config.strip():
            p = Path(optional_config).expanduser().resolve()
            if p.is_file():
                st.code(p.read_text(encoding="utf-8"), language="yaml")
            else:
                st.error("Optional YAML path is not a file.")
        else:
            st.info(
                "No `run_config.yaml` / `config.yaml` in the run folder.\n\n"
                "Copy the YAML you used into that folder as **`run_config.yaml`**, "
                "or set **Optional: path to strategy YAML** in the sidebar."
            )


if __name__ == "__main__":
    main()
