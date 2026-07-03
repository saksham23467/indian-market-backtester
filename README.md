# backtester

An event-driven algorithmic trading **backtesting engine for Indian markets** (NSE/BSE), written in modern Python (3.11+).

> Status: **pre-alpha.** Core pieces are now wired (CSV / synthetic data, execution simulator, `PortfolioManager`, risk checks, analytics export, and a YAML-driven CLI). Some modules remain stubs or need production hardening — see tests and source docstrings.

---

## Features (planned)

- **Event-driven core** — decoupled `MarketEvent` / `SignalEvent` / `OrderEvent` / `FillEvent` flow.
- **Indian-market aware** — NSE/BSE symbols, F&O lot sizes, IST market hours (09:15–15:30), trading-day calendar.
- **Realistic costs** — placeholder `IndianBrokerageModel` for STT/CTT, GST, SEBI turnover, stamp duty, and exchange transaction charges.
- **Pluggable components** — abstract base classes for `DataHandler`, `Strategy`, `ExecutionHandler`, `Portfolio`, and `SlippageModel`.
- **Performance analytics** — Sharpe, Sortino, max drawdown, CAGR, equity-curve plots.
- **Typed and strict** — type hints across the package; run `mypy backtester` (strict defaults with small overrides for third-party stubs and tests).
- **Pydantic v2 config** — YAML-driven, validated configuration.

---

## Architecture

```
DataHandler ──MarketEvent──► EventQueue
                              │
                              ▼
                          Strategy ──SignalEvent──► EventQueue
                                                     │
                                                     ▼
                                                 Portfolio ──OrderEvent──► EventQueue
                                                                            │
                                                                            ▼
                                                                       ExecutionHandler
                                                                            │
                                                                            ▼  FillEvent
                                                                       EventQueue
                                                                            │
                                                                            ▼
                                                                        Portfolio ──► Analytics
```

The `BacktestEngine` (`backtester.core.engine.BacktestEngine`) drives the loop: it pulls market data, dispatches events, and updates the portfolio state until the simulation clock exhausts the configured date range.

---

## Repository layout

```
.
├── config/           # Sample YAML (e.g. sample_sma.yaml, sample_nifty_options.yaml)
├── examples/         # Thin entrypoints (e.g. run_sma_backtest.py → package example)
├── requirements.txt
├── dashboard/      # Streamlit viewer for a single run folder (equity_curve.csv, metrics.json, …)
└── backtester/
    ├── core/         # Events, EventQueue, BacktestEngine, SimulationClock, logging
    ├── data/         # DataHandler ABC, CSV / NSE handlers, symbol helpers
    ├── strategy/     # Strategy ABC and example strategies
    ├── execution/    # ExecutionHandler, SlippageModel, IndianBrokerageModel
    ├── portfolio/    # Portfolio ABC, PortfolioManager, Position, RiskManager
    ├── broker/       # PaperBroker, BrokerInterface, Zerodha Kite skeleton (KiteAdapter)
    ├── analytics/    # Metrics, performance reports, plotting
    ├── config/       # Pydantic schemas, YAML loader, NSE market calendar, default.yaml
    ├── tests/        # pytest suite
    └── examples/     # Runnable example backtests (same names as top-level shims)
```

---

## Installation

Requires Python **3.11+**.

```bash
git clone <this-repo>.git backtester
cd backtester

python3.11 -m venv .venv
source .venv/bin/activate

pip install --upgrade pip
pip install -e ".[dev]"
```

Or, using `requirements.txt` (installs the package in **editable** mode plus dev tools):

```bash
pip install -r requirements.txt
```

---

## End-to-end walkthrough (SMA crossover)

The file [`config/sample_sma.yaml`](config/sample_sma.yaml) is a **ready-to-run** example:

| Piece | What it does |
|-------|----------------|
| **Data** | `data.path` targets `data/nifty_sma_example.csv` (not shipped). If that file **does not exist**, the runner logs a warning and uses the **built-in synthetic NIFTY-style** multi-symbol OHLCV generator instead. |
| **Strategy** | `MovingAverageCross` (`fast` / `slow` / `quantity` in `strategy.params`). |
| **Costs** | `execution.slippage_bps` + `ExecutionSimulator`; `transaction_costs` drives `BrokerageCalculator` on each fill. |
| **Risk** | `risk.*` limits map to `RiskManager` / `RiskLimits` (position size, capital per trade, trades per day, square-off time). |
| **Outputs** | `export_backtest_analytics` writes `trades.csv`, `orders.csv`, `fills.csv`, `equity_curve.csv`, `metrics.json`, `report.html`, and (when `output.write_charts` is `true`) PNG charts. The committed sample uses `write_charts: false` for headless/CI safety—flip it to `true` locally for embedded matplotlib images. |

From the **repository root** (the directory that contains `config/` and the `backtester/` package):

```bash
python3 -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install --upgrade pip
pip install -r requirements.txt

python -m backtester run --config config/sample_sma.yaml
python examples/run_sma_backtest.py   # equivalent helper

pytest
```

On **macOS**, `pytest` skips collecting `backtester/tests/test_data.py` by default (importing Pandas/NumPy can segfault on some Python builds linked against Accelerate). To run those tests anyway: `RUN_DATA_TESTS=1 pytest`.

`examples/run_sma_backtest.py` resolves `config/sample_sma.yaml` relative to the repo root and prints the same `PerformanceReport.summary()` as the CLI.

### Streamlit dashboard (run artefacts)

Install the optional extra, then launch the viewer from the **repository root** (so `backtester` is importable and paths like `runs/latest` resolve):

```bash
pip install -e ".[dashboard]"
export DASHBOARD_RUN_DIR=runs/latest   # optional default for the sidebar text field
streamlit run dashboard/app.py
```

Pick the **output directory** from your backtest YAML (`output.directory`, e.g. `./runs/latest`). The app loads `equity_curve.csv`, `metrics.json`, `trades.csv`, `orders.csv`, and `fills.csv` when present. For the **strategy** tab, either copy your run YAML into that folder as `run_config.yaml`, or paste the path in the sidebar.

---

## Quickstart (CLI)

From the repository root (or any working directory where paths in your YAML resolve correctly):

```bash
python -m backtester run --config config/sample_sma.yaml
```

For a minimal buy-and-hold smoke config, use `config/sample.yaml`.

For **Nifty index options** (short straddle / strangle / iron condor on a model `OptionMultiLegBook`), use `config/sample_nifty_options.yaml`. Mark-to-model PnL is merged into total equity and appears as `options_model_pnl` in `PerformanceReport.extras` and in the printed summary when non-zero. There are typically **no equity fills**, so `num_trades` may stay `0` even when the options overlay moves.

This will:

1. Load and validate YAML via Pydantic (`backtester.config.load_config`).
2. Build a `CSVDataHandler` (CSV file, **or synthetic** OHLCV when `data.path` is `null` / missing on disk — see the SMA walkthrough above).
3. Instantiate the requested strategy, `PortfolioManager`, `ExecutionSimulator`, `RiskManager`, and `BrokerageCalculator`.
4. Run the `BacktestEngine` event loop (fills at the **next** bar open, MTM on each bar’s **close**).
5. Write `trades.csv`, `orders.csv`, `fills.csv`, `equity_curve.csv`, `metrics.json`, and `report.html` under `output.directory` (plus PNG charts when `output.write_charts` is `true`).
6. Print a `PerformanceReport.summary()` block to stdout.

**macOS note:** a small number of NumPy builds crash during import (Accelerate / `polyfit` self-test). If `python -m backtester run …` exits with a segfault before logging anything, upgrade/downgrade NumPy or run inside Linux CI/Docker. The rest of the test suite avoids importing `pandas` where possible.

---

## Quickstart (library)

```python
from pathlib import Path

from backtester.config.loader import load_config
from backtester.runner.backtest import run_from_config

cfg = load_config(Path("config/sample_sma.yaml"))
report = run_from_config(cfg)
print(report.summary())
```

Run legacy example entrypoints (may print notices if they are not yet fully aligned with the CLI):

```bash
python -m backtester.examples.run_buy_and_hold
python -m backtester.examples.run_ma_crossover
```

---

## Configuration

Validated YAML lives under [`backtester/config/default.yaml`](backtester/config/default.yaml) (package default) and [`config/sample.yaml`](config/sample.yaml) (repo-root sample for the CLI).

Key sections:

| Block | Purpose |
|-------|---------|
| `backtest` | `start_date`, `end_date`, `initial_capital`, `base_currency` |
| `data` | `source`, `path` (CSV file or `null` for synthetic), `symbols`, `timezone` |
| `strategy` | `name` (`BuyAndHold`, `MovingAverageCross`, `SMACrossover`) and `params` |
| `execution` | `slippage_bps`, `volume_participation`, `cost_product`, nested `brokerage` |
| `market` | `exchange`, `timezone`, `session` |
| `risk` | Optional limits mapped to `RiskLimits` (see `backtester/portfolio/risk.py`) |
| `output` | `directory` (relative paths resolve against the **YAML file’s directory**), `write_charts` |
| `transaction_costs` | Optional Indian cost model overrides (`TransactionCostsConfig`) |
| `logging` | `level`, `json` |

```yaml
backtest:
  start_date: "2023-01-02"
  end_date: "2024-12-31"
  initial_capital: 1000000.0
  base_currency: INR

data:
  source: csv
  path: ./data/nifty50_daily.csv
  symbols: [RELIANCE, TCS, INFY, HDFCBANK]

strategy:
  name: MovingAverageCross
  params: { fast: 20, slow: 50 }

execution:
  slippage_bps: 5
  brokerage:
    model: indian_discount
    flat_per_order: 20.0

market:
  exchange: NSE
  timezone: Asia/Kolkata
  session: { open: "09:15", close: "15:30" }

output:
  directory: ./runs/latest
  write_charts: true

risk: {}

logging: { level: INFO, json: false }
```

---

## Indian-market specifics

- **Timezone**: `Asia/Kolkata` (IST) via `zoneinfo`.
- **Session**: `09:15` – `15:30` (regular cash market).
- **Holidays**: maintained in [`backtester/config/market_calendar.py`](backtester/config/market_calendar.py) (placeholder list — populate with the NSE annual holiday schedule).
- **Costs** (placeholders, see [`backtester/execution/costs.py`](backtester/execution/costs.py)):
  - STT: 0.1% (delivery, both sides), 0.025% (intraday equity sell).
  - GST: 18% on (brokerage + transaction charges + SEBI fee).
  - SEBI turnover: ₹10 per crore.
  - Stamp duty: 0.015% on buy (delivery).
  - Exchange transaction: NSE ~0.00297%, BSE ~0.00375%.
- **F&O**: lot-size lookup table in [`backtester/data/symbols.py`](backtester/data/symbols.py).

> All of the above are placeholders intended to be filled in with current rates. **Verify against SEBI / NSE / BSE official schedules before using in production research.**

---

## Development

From the **repository root**, the usual quality gate is:

```bash
python3 -m black --check .
python3 -m ruff check .
python3 -m pytest
python3 -m mypy backtester
python3 -m backtester run --config config/sample_sma.yaml
```

Install dev tools (including `pandas-stubs` for mypy) with:

```bash
pip install -e ".[dev]"
```

Auto-format and fix lint where safe:

```bash
python3 -m black .
python3 -m ruff check . --fix
```

### Tests and macOS

- On **macOS**, `pytest` skips collecting `backtester/tests/test_data.py` and `test_ticks.py` by default (importing Pandas/NumPy can segfault on some Python builds linked against Accelerate). To run those tests anyway: `RUN_DATA_TESTS=1 pytest`.
- The CLI backtest (`python -m backtester run …`) imports the full stack; if it exits with **signal 139** (segfault) before logging, use Linux CI/Docker or adjust your NumPy wheel — see the note in **Quickstart** below.

Optional coverage report:

```bash
pytest --cov=backtester --cov-report=term-missing
```

---

## Roadmap

- [x] `CSVDataHandler` (OHLCV, multi-symbol, IST, synthetic fallback).
- [x] `BacktestEngine` event loop (market → execution → portfolio MTM → strategy → risk-gated orders).
- [x] `PortfolioManager` with PnL / histories / YAML-driven `RiskManager`.
- [x] `ExecutionSimulator` with slippage bps + participation cap.
- [x] Analytics export (`metrics.json`, CSVs, HTML report).
- [ ] Populate / verify NSE holiday calendar and session edge cases.
- [ ] Walk-forward / parameter-sweep harness.
- [ ] Additional data sources (`nse`, `yfinance`) beyond CSV.
- [ ] Zerodha Kite skeleton (`KiteAdapter`) — extend with production hardening if needed.

---

## Zerodha Kite (experimental adapter)

This repository includes a **skeleton** Zerodha adapter at
`backtester.broker.zerodha.KiteAdapter`. It is **not** a turnkey live-trading
system.

### Warnings (read before using any real credentials)

1. **No investment advice** — Anything involving a live broker account can lose
   money. You are responsible for correctness, compliance, and risk limits.
2. **Default is safe for orders** — `place_order()` and `cancel_order()` **raise**
   unless the environment variable `ENABLE_LIVE_TRADING` is explicitly set to
   `true`, `1`, or `yes` (case-insensitive). The default is **off**; leaving it
   unset or `false` prevents accidental remote order placement from this adapter.
3. **Never commit secrets** — Use a local `.env` file (gitignored) copied from
   `.env.example`. Only the **example** file belongs in version control.
4. **Read-only calls still use your token** — `fetch_historical_data`,
   `get_positions`, and `get_margins` can contact Zerodha when `kiteconnect` is
   installed and `connect()` has run. Treat API keys and access tokens like
   passwords; rotate tokens and restrict app permissions on the Zerodha developer
   portal.
5. **`subscribe_ticks` is unimplemented** — It exists to document the intended
   surface; wire `KiteTicker` yourself if you need websockets, with your own
   operational safeguards.

Install the official client (optional extra):

```bash
pip install -e ".[zerodha]"
# or: pip install "kiteconnect>=4.0"
```

Environment variables are documented in **`.env.example`** at the repository root.

---

## Disclaimer

This project is for **educational and research purposes only**. It does not constitute investment advice. Backtested results are not indicative of future performance. Always validate strategies with paper trading before deploying real capital.

## License

MIT — see project metadata in `pyproject.toml`.
