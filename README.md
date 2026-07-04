# FableTrader

A retail-grade **systematic trading research & execution framework**. Not a
hedge fund in one file — a scientific pipeline where strategies must *earn*
their way into capital through statistical validation.

## Core discipline (enforced in code, not by convention)

| Rule | Enforced by |
|---|---|
| Exactly ONE strategy enabled at a time | `core/config.py` refuses to start otherwise |
| Risk parameters read-only after startup | `risk` config section is deep-frozen (`MappingProxyType`) |
| ≥10 years of history, delisted tickers required | `research/backtest.py` raises `REFUSED` |
| ≥3 walk-forward folds, no in-sample tuning | `research/backtest.py` |
| Slippage 3bps + 5bps/1% ADV, 2–4% borrow drag, 150ms latency | `research/costs.py`, applied to every fill |
| Edge ≥ 3× all-in friction or no trade | `risk/engine.py` cost filter |
| Spread ≤ 5bps and ADV ≥ $20M or veto | `risk/engine.py` liquidity guard |
| Half-Kelly, 2% heat cap, 10% vol target, −20% at 12% vol | `risk/engine.py` sizing |
| 6% daily DD → liquidate + manual reset; 4 losers → half size 48h; β-drift > 0.3 → halt | `risk/engine.py` kill switches |
| Paper Sharpe < 50% of backtest → auto-retire + post-mortem | `research/edge_decay.py` |
| ML must beat linear by >0.2 Sharpe with less variance | `research/backtest.py::ml_gate` |

## Layout

```
config.yaml         # every threshold, documented; risk section frozen at start
core/               # config loader, JSON decision journal
data/               # SQLite + Parquet store (no external DB in v1)
research/           # universe builder, cost model, backtest engine,
                    # edge-decay monitor, attribution, hypothesis.md,
                    # dead_strategies/ post-mortems
strategies/         # pairs_trading (ACTIVE), momentum_fscore (disabled)
risk/               # risk engine + master kill switch
execution/          # Alpaca paper adapter + mock broker for self-tests
dashboard/          # Streamlit monitor (logs, strategy tracker, kill switch)
scripts/            # setup, mock data, demo backtest
tests/              # Phase 1-C self-test suite
```

## Quick start

```bash
pip install -r requirements.txt
python scripts/setup_env.py          # creates .env, SQLite schema, dirs
# >>> paste your Alpaca keys into .env before paper trading <<<

pytest tests/ -q                     # Phase 1-C self-test (mock ws + rejections)
python scripts/run_demo_backtest.py  # walk-forward demo on synthetic data

streamlit run dashboard/app.py       # monitor at http://localhost:8501
```

### Docker

```bash
docker build -t fabletrader .
docker run -p 8501:8501 --env-file .env fabletrader
# dashboard at http://localhost:8501
```

## Dashboard

- **System Health & Logs** — live human-readable stream of the JSON decision
  journal: signal, expected edge, friction, risk contribution, liquidity
  check pass/fail, regime classification, veto reason.
- **Core Strategy Tracker** — Sharpe and max drawdown for the single enabled
  strategy, equity curve, open positions.
- **Master Kill Switch** — red button that liquidates all open positions and
  writes a persistent manual-override lock to SQLite. Survives restarts;
  only a human confirmation resets it.

## Phase gates

- **Phase 1 → live paper:** paste keys in `.env`; strategy runs paper-only.
- **Phase 1 → Phase 2:** requires Sharpe > 1.0 over a 90-day paper trade
  (`phase2_gate` in config). Only then may mean-reversion, XGBoost/ElasticNet
  factor combining, or the Isolation-Forest moonshot scanner be considered —
  each with its own hypothesis entry first.

## Hypothesis ledger

New strategies start in `research/hypothesis.md` as a falsifiable statement
("I believe X exists because Y; it should manifest as Z") with explicit
falsification criteria. No ML until the non-ML baseline is validated.
