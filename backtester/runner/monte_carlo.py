"""Monte Carlo simulation by reshuffling / resampling trade cashflow impacts."""

from __future__ import annotations

import csv
import json
import logging
import math
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from backtester.analytics import metrics

logger = logging.getLogger(__name__)

__all__ = [
    "MonteCarloConfig",
    "MonteCarloSummary",
    "load_initial_capital_from_run",
    "load_trade_net_increments",
    "percentile",
    "resolve_run_directory",
    "run_monte_carlo_trade_shuffle",
    "simulate_bootstrap_path",
    "simulate_permutation_path",
]


SimulationMode = Literal["bootstrap", "permute"]


@dataclass(frozen=True, slots=True)
class MonteCarloConfig:
    """Monte Carlo on trades exported from a prior backtest run directory."""

    run_directory: Path
    simulations: int = 10_000
    seed: int = 42
    ruin_threshold: float = 0.0
    mode: SimulationMode = "bootstrap"


@dataclass(slots=True)
class MonteCarloSummary:
    n_simulations: int
    n_trades: int
    initial_capital: float
    mode: SimulationMode
    ruin_probability: float
    final_capital_p2_5: float
    final_capital_p50: float
    final_capital_p97_5: float
    max_drawdown_p50: float
    max_drawdown_p90: float
    max_drawdown_p97_5: float


def resolve_run_directory(run_id: str, *, base: Path | None = None) -> Path:
    """Resolve ``run_id`` to a directory containing ``trades.csv``."""
    cwd = Path.cwd() if base is None else Path(base)
    rid = run_id.strip()
    if not rid:
        raise ValueError("run_id must be non-empty")

    candidates: list[Path] = []
    p = Path(rid)
    if p.is_absolute():
        candidates.append(p.resolve())
    else:
        candidates.append((cwd / rid).resolve())
        candidates.append((cwd / "runs" / rid).resolve())

    seen: set[Path] = set()
    for c in candidates:
        if c in seen:
            continue
        seen.add(c)
        if c.is_dir() and (c / "trades.csv").is_file():
            return c

    raise FileNotFoundError(
        f"No run directory with trades.csv found for run_id={run_id!r}. "
        f"Tried: {', '.join(str(x) for x in candidates)}"
    )


def load_initial_capital_from_run(run_dir: Path) -> float:
    mj = run_dir / "metrics.json"
    if mj.is_file():
        data = json.loads(mj.read_text(encoding="utf-8"))
        ic = data.get("initial_capital")
        if isinstance(ic, (int, float)) and float(ic) > 0:
            return float(ic)
    eq_path = run_dir / "equity_curve.csv"
    if eq_path.is_file():
        with eq_path.open(encoding="utf-8") as fh:
            r = csv.DictReader(fh)
            row = next(r, None)
            if row and "equity" in row:
                v = float(row["equity"])
                if v > 0:
                    return v
    raise FileNotFoundError(
        f"Could not determine initial capital for {run_dir}: "
        "need metrics.json with initial_capital or equity_curve.csv with first equity row."
    )


def load_trade_net_increments(run_dir: Path) -> list[float]:
    """Per-trade net cash impact: ``realized_pnl - commission - slippage``."""
    path = run_dir / "trades.csv"
    if not path.is_file():
        raise FileNotFoundError(f"Missing trades.csv under {run_dir}")
    out: list[float] = []
    with path.open(encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        required = {"realized_pnl", "commission", "slippage"}
        if reader.fieldnames is None or not required.issubset(set(reader.fieldnames)):
            raise ValueError(f"trades.csv must have columns {required}, got {reader.fieldnames!r}")
        for row in reader:
            pnl = float(row["realized_pnl"])
            comm = float(row["commission"])
            slip = float(row["slippage"])
            out.append(pnl - comm - slip)
    return out


def simulate_permutation_path(
    initial_capital: float,
    increments: list[float],
    rng: random.Random,
    *,
    ruin_threshold: float,
) -> tuple[list[float], float, float, bool]:
    """Shuffle trade impacts (without replacement); same multiset sum → fixed terminal capital."""
    perm = list(increments)
    rng.shuffle(perm)
    eq: list[float] = [float(initial_capital)]
    for d in perm:
        eq.append(eq[-1] + float(d))
    mdd = metrics.max_drawdown(eq)
    mneq = min(eq)
    ruined = mneq <= ruin_threshold
    return eq, mdd, mneq, ruined


def simulate_bootstrap_path(
    initial_capital: float,
    increments: list[float],
    rng: random.Random,
    *,
    ruin_threshold: float,
) -> tuple[list[float], float, float, bool]:
    """Draw ``len(increments)`` trade impacts with replacement (terminal capital varies)."""
    eq: list[float] = [float(initial_capital)]
    n = len(increments)
    for _ in range(n):
        d = float(rng.choice(increments))
        eq.append(eq[-1] + d)
    mdd = metrics.max_drawdown(eq)
    mneq = min(eq)
    ruined = mneq <= ruin_threshold
    return eq, mdd, mneq, ruined


def percentile(sorted_vals: list[float], p: float) -> float:
    if not sorted_vals:
        return float("nan")
    if len(sorted_vals) == 1:
        return sorted_vals[0]
    p = max(0.0, min(1.0, p))
    k = (len(sorted_vals) - 1) * p
    lo = math.floor(k)
    hi = math.ceil(k)
    if lo == hi:
        return sorted_vals[lo]
    w = k - lo
    return sorted_vals[lo] * (1.0 - w) + sorted_vals[hi] * w


def run_monte_carlo_trade_shuffle(
    cfg: MonteCarloConfig,
) -> tuple[list[dict[str, Any]], MonteCarloSummary]:
    """Write ``monte_carlo_results.csv`` and ``monte_carlo_report.html`` under the run directory."""
    run_dir = cfg.run_directory.resolve()
    initial = load_initial_capital_from_run(run_dir)
    incs = load_trade_net_increments(run_dir)
    if not incs:
        raise ValueError(f"No trades in {run_dir / 'trades.csv'}; nothing to simulate.")

    rng = random.Random(cfg.seed)
    finals: list[float] = []
    mdds: list[float] = []
    ruins = 0
    rows: list[dict[str, Any]] = []

    sim_fn = simulate_bootstrap_path if cfg.mode == "bootstrap" else simulate_permutation_path

    for sim_id in range(1, cfg.simulations + 1):
        eq, mdd, mneq, ruined = sim_fn(initial, incs, rng, ruin_threshold=cfg.ruin_threshold)
        final = eq[-1]
        finals.append(final)
        mdds.append(mdd)
        if ruined:
            ruins += 1
        rows.append(
            {
                "simulation_id": sim_id,
                "mode": cfg.mode,
                "final_capital": final,
                "max_drawdown": mdd,
                "min_equity": mneq,
                "ruined": int(ruined),
            }
        )

    finals_s = sorted(finals)
    mdds_s = sorted(mdds)
    summary = MonteCarloSummary(
        n_simulations=cfg.simulations,
        n_trades=len(incs),
        initial_capital=initial,
        mode=cfg.mode,
        ruin_probability=ruins / float(cfg.simulations),
        final_capital_p2_5=percentile(finals_s, 0.025),
        final_capital_p50=percentile(finals_s, 0.50),
        final_capital_p97_5=percentile(finals_s, 0.975),
        max_drawdown_p50=percentile(mdds_s, 0.50),
        max_drawdown_p90=percentile(mdds_s, 0.90),
        max_drawdown_p97_5=percentile(mdds_s, 0.975),
    )

    csv_path = run_dir / "monte_carlo_results.csv"
    _write_results_csv(rows, csv_path)
    html_path = run_dir / "monte_carlo_report.html"
    _write_report_html(summary, cfg, incs, html_path)

    logger.info("Monte Carlo wrote %s and %s", csv_path, html_path)
    return rows, summary


def _write_results_csv(rows: list[dict[str, Any]], path: Path) -> None:
    cols = ["simulation_id", "mode", "final_capital", "max_drawdown", "min_equity", "ruined"]
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow(r)


def _html_escape(s: str) -> str:
    return s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;").replace('"', "&quot;")


def _write_report_html(
    summary: MonteCarloSummary, cfg: MonteCarloConfig, incs: list[float], path: Path
) -> None:
    invariant_note = ""
    if cfg.mode == "permute":
        fixed_final = summary.initial_capital + sum(incs)
        invariant_note = (
            f"<p><em>Permute mode:</em> terminal capital is fixed at "
            f"<strong>{fixed_final:,.2f}</strong> (sum of trade impacts invariant); "
            f"drawdown and ruin statistics reflect <strong>order risk</strong> only.</p>"
        )

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8"/>
  <title>Monte Carlo report</title>
  <style>
    body {{ font-family: system-ui, sans-serif; margin: 2rem; max-width: 900px; }}
    table {{ border-collapse: collapse; width: 100%; margin: 1rem 0; }}
    th, td {{ border: 1px solid #ccc; padding: 0.4rem 0.6rem; text-align: left; }}
    th {{ background: #f4f4f4; }}
    td.num {{ text-align: right; font-variant-numeric: tabular-nums; }}
  </style>
</head>
<body>
  <h1>Monte Carlo (trade cashflow resampling)</h1>
  <p>Run directory: <code>{_html_escape(str(cfg.run_directory))}</code></p>
  <p>Mode: <strong>{_html_escape(cfg.mode)}</strong> · Simulations: {cfg.simulations} · Seed: {cfg.seed} ·
     Ruin threshold (min equity): {cfg.ruin_threshold}</p>
  <p>Trades loaded: {summary.n_trades} · Initial capital: {summary.initial_capital:,.2f}</p>
  {invariant_note}
  <h2>Summary</h2>
  <table>
    <tr><th>Probability of ruin</th><td class="num">{summary.ruin_probability:.4f}</td></tr>
    <tr><th>Final capital 2.5% / 50% / 97.5%</th>
        <td class="num">{summary.final_capital_p2_5:,.2f} / {summary.final_capital_p50:,.2f} / {summary.final_capital_p97_5:,.2f}</td></tr>
    <tr><th>Max drawdown 50% / 90% / 97.5% (path)</th>
        <td class="num">{summary.max_drawdown_p50:.4f} / {summary.max_drawdown_p90:.4f} / {summary.max_drawdown_p97_5:.4f}</td></tr>
  </table>
  <p>Per-path details: <code>monte_carlo_results.csv</code></p>
</body>
</html>
"""
    path.write_text(html, encoding="utf-8")
