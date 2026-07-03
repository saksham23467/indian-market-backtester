"""``python -m backtester run`` implementation."""

from __future__ import annotations

import argparse
import logging
import os
import sys
from pathlib import Path

logger = logging.getLogger(__name__)


def _cmd_run(args: argparse.Namespace) -> int:
    os.environ.setdefault("MPLBACKEND", "Agg")
    from backtester.config.loader import load_config
    from backtester.runner.backtest import run_from_config

    cfg_path = Path(args.config)
    if not cfg_path.is_file():
        print(f"error: config file not found: {cfg_path}", file=sys.stderr)
        return 2

    cfg = load_config(cfg_path)
    report = run_from_config(cfg)
    print()
    print(report.summary())
    return 0


def _cmd_optimize(args: argparse.Namespace) -> int:
    os.environ.setdefault("MPLBACKEND", "Agg")
    from backtester.config.optimize_loader import load_optimize_job
    from backtester.core.logging_config import setup_logging
    from backtester.runner.optimize import run_optimization, summarize_best

    cfg_path = Path(args.config)
    if not cfg_path.is_file():
        print(f"error: config file not found: {cfg_path}", file=sys.stderr)
        return 2

    job = load_optimize_job(cfg_path)
    try:
        setup_logging(level=job.template.logging.level, json=job.template.logging.json_format)
    except NotImplementedError:
        import logging as _logging

        _logging.basicConfig(level=getattr(_logging, job.template.logging.level, _logging.INFO))

    rows = run_optimization(job)
    best = summarize_best(rows)
    print()
    print(
        f"Trials: {len(rows)}  Results: {job.optimization.output_directory / job.optimization.results_csv}"
    )
    if best and not best.error:
        print(
            f"Best trial {best.trial_id} params={best.params} "
            f"objective={job.optimization.objective}={best.objective_raw}"
        )
    elif best is None:
        print("No successful trials.")
    return 0


def _cmd_walk_forward(args: argparse.Namespace) -> int:
    os.environ.setdefault("MPLBACKEND", "Agg")
    from backtester.config.walk_forward_loader import load_walk_forward_job
    from backtester.core.logging_config import setup_logging
    from backtester.runner.walk_forward import run_walk_forward

    cfg_path = Path(args.config)
    if not cfg_path.is_file():
        print(f"error: config file not found: {cfg_path}", file=sys.stderr)
        return 2

    job = load_walk_forward_job(cfg_path)
    try:
        setup_logging(level=job.template.logging.level, json=job.template.logging.json_format)
    except NotImplementedError:
        import logging as _logging

        _logging.basicConfig(level=getattr(_logging, job.template.logging.level, _logging.INFO))

    folds, warnings = run_walk_forward(job)
    wf = job.walk_forward
    print()
    print(
        f"Folds: {len(folds)}  CSV: {wf.output_directory / wf.results_csv}  "
        f"HTML: {wf.output_directory / wf.report_html}"
    )
    for w in warnings[:3]:
        print(f"  note: {w}")
    if len(warnings) > 3:
        print(f"  ... and {len(warnings) - 3} more (see HTML report)")
    return 0


def _cmd_monte_carlo(args: argparse.Namespace) -> int:
    from backtester.runner.monte_carlo import (
        MonteCarloConfig,
        resolve_run_directory,
        run_monte_carlo_trade_shuffle,
    )

    run_dir = resolve_run_directory(args.run_id)
    cfg = MonteCarloConfig(
        run_directory=run_dir,
        simulations=int(args.simulations),
        seed=int(args.seed),
        ruin_threshold=float(args.ruin_threshold),
        mode=args.mode,
    )
    _rows, summary = run_monte_carlo_trade_shuffle(cfg)
    print()
    print(f"Run: {run_dir}")
    print(f"Mode: {summary.mode}  Simulations: {summary.n_simulations}  Trades: {summary.n_trades}")
    print(f"Ruin P: {summary.ruin_probability:.4f}")
    print(
        f"Final capital 2.5%/50%/97.5%: {summary.final_capital_p2_5:,.2f} / "
        f"{summary.final_capital_p50:,.2f} / {summary.final_capital_p97_5:,.2f}"
    )
    print(f"Wrote {run_dir / 'monte_carlo_results.csv'} and {run_dir / 'monte_carlo_report.html'}")
    return 0


def _cmd_paper(args: argparse.Namespace) -> int:
    os.environ.setdefault("MPLBACKEND", "Agg")
    from backtester.config.paper_loader import load_paper_config
    from backtester.runner.paper import run_paper_trading

    cfg_path = Path(args.config)
    if not cfg_path.is_file():
        print(f"error: config file not found: {cfg_path}", file=sys.stderr)
        return 2

    cfg = load_paper_config(cfg_path)
    broker = run_paper_trading(cfg)
    print()
    print(f"Paper session finished. Final equity: {broker.account_equity():,.2f} INR")
    print(f"Open positions: {len(broker.positions_snapshot())}")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="backtester", description="Indian-markets backtester")
    sub = parser.add_subparsers(dest="command", required=True)

    run_p = sub.add_parser("run", help="Run a YAML-driven backtest")
    run_p.add_argument(
        "--config",
        type=Path,
        required=True,
        help="Path to validated YAML (see config/sample.yaml in the repo root)",
    )
    run_p.set_defaults(func=_cmd_run)

    opt_p = sub.add_parser(
        "optimize",
        help="Grid or random search over strategy params (in-sample scoring; see YAML docs)",
    )
    opt_p.add_argument(
        "--config",
        type=Path,
        required=True,
        help="Optimization YAML (e.g. config/optimize.yaml)",
    )
    opt_p.set_defaults(func=_cmd_optimize)

    wf_p = sub.add_parser(
        "walk-forward",
        help="Rolling walk-forward optimize on train, evaluate OOS on test (see config/walk_forward.yaml)",
    )
    wf_p.add_argument(
        "--config",
        type=Path,
        required=True,
        help="Walk-forward YAML (e.g. config/walk_forward.yaml)",
    )
    wf_p.set_defaults(func=_cmd_walk_forward)

    mc_p = sub.add_parser(
        "monte-carlo",
        help="Monte Carlo on trade cashflows from a prior run (trades.csv + metrics.json)",
    )
    mc_p.add_argument(
        "--run-id",
        dest="run_id",
        required=True,
        help="Run directory or id (e.g. runs/sma_example or sma_example under ./runs/)",
    )
    mc_p.add_argument("--simulations", type=int, default=10_000, help="Number of simulated paths")
    mc_p.add_argument("--seed", type=int, default=42, help="RNG seed (reproducible paths)")
    mc_p.add_argument(
        "--ruin-threshold",
        type=float,
        default=0.0,
        help="Ruin if minimum equity along a path is at or below this value",
    )
    mc_p.add_argument(
        "--mode",
        choices=("bootstrap", "permute"),
        default="bootstrap",
        help="bootstrap = sample trades with replacement (CI for terminal capital); "
        "permute = shuffle without replacement (fixed terminal sum, order risk only)",
    )
    mc_p.set_defaults(func=_cmd_monte_carlo)

    paper_p = sub.add_parser(
        "paper",
        help="Paper trading: replay ticks from CSV (or mock websocket), virtual orders, logs",
    )
    paper_p.add_argument(
        "--config",
        type=Path,
        required=True,
        help="Paper YAML (see config/paper.yaml in the repo root)",
    )
    paper_p.set_defaults(func=_cmd_paper)

    ns = parser.parse_args(argv)
    return int(ns.func(ns))


if __name__ == "__main__":
    raise SystemExit(main())
