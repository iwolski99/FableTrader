"""End-to-end pipeline demo on synthetic data.

Generates the mock 11-year dataset (if absent), runs the pairs-trading
strategy through the walk-forward backtest engine with full friction, then
prints the report and an attribution summary. Verifies the whole research
pipeline wiring — the numbers themselves are synthetic and meaningless.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import pandas as pd

from data.store import Store
from research.attribution import build_report
from research.backtest import BacktestEngine
from strategies import load_active_strategy


def main() -> None:
    store = Store()
    bars_path = store.parquet_dir / "mock_bars_daily.parquet"
    if not bars_path.exists():
        from scripts.generate_mock_data import main as gen
        gen()
    data = pd.read_parquet(bars_path)

    strategy = load_active_strategy()
    print(f"Running walk-forward backtest: {strategy.name}")
    engine = BacktestEngine(data)
    report = engine.walk_forward(strategy)
    print(json.dumps(report.summary(), indent=2))

    # Attribution vs. simple synthetic factor proxies built from the panel.
    closes = data.pivot_table(index="date", columns="symbol", values="close")
    rets = closes.pct_change()
    factors = pd.DataFrame({
        "momentum": rets.mean(axis=1).rolling(60).mean().shift(1)
        * np.sign(rets.mean(axis=1)),
        "carry": rets.mean(axis=1) * 0.0,  # no carry proxy in mock data
        "mean_reversion": -rets.mean(axis=1).shift(1),
    })
    attribution = build_report(strategy.name, report.oos_returns,
                               store.closed_trades(strategy.name), factors)
    print(json.dumps(attribution, indent=2, default=str))

    store.upsert_strategy_status(strategy.name, state="PAPER",
                                 backtest_sharpe=report.sharpe)
    print("\nStrategy status stored; backtest Sharpe recorded for the "
          "edge-decay monitor baseline.")


if __name__ == "__main__":
    main()
