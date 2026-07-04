"""Generate a synthetic 11-year daily dataset for pipeline verification.

Includes cointegrated sector pairs (so pairs_trading has something to find),
delisted tickers (survivorship-bias guard requires them), and realistic
ADV/spread columns. Writes parquet via the Store.

This is TEST SCAFFOLDING — real research runs on real vendor data with
delistings included.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import pandas as pd

from data.store import Store

SECTORS = {
    "Energy": ["XOM_S", "CVX_S", "COP_S", "OXY_S"],
    "Tech": ["MSF_S", "APL_S", "ORC_S", "IBM_S"],
    "Banks": ["JPM_S", "BAC_S", "WFC_S", "DELISTED_BANK"],
}


def generate(years: int = 11, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range(end="2026-06-30", periods=int(252 * years))
    frames = []

    for sector, symbols in SECTORS.items():
        # Common sector factor + pairwise cointegration: leader random walk,
        # followers = leader + stationary AR(1) spread.
        leader_log = np.cumsum(rng.normal(0.0002, 0.012, len(dates))) + np.log(80)
        for i, sym in enumerate(symbols):
            if i == 0:
                log_price = leader_log
            else:
                spread = np.zeros(len(dates))
                for t in range(1, len(dates)):
                    # AR(1) phi=0.85 -> half-life ~4.3 days: passes the <5d filter
                    spread[t] = 0.85 * spread[t - 1] + rng.normal(0, 0.008)
                log_price = leader_log + 0.1 * i + spread
            price = np.exp(log_price)

            delisted = sym.startswith("DELISTED")
            n = len(dates) if not delisted else int(len(dates) * 0.6)

            df = pd.DataFrame({
                "date": dates[:n],
                "symbol": sym,
                "close": price[:n],
                "open": price[:n] * (1 + rng.normal(0, 0.001, n)),
                "high": price[:n] * (1 + np.abs(rng.normal(0, 0.004, n))),
                "low": price[:n] * (1 - np.abs(rng.normal(0, 0.004, n))),
                "volume": rng.integers(1_000_000, 8_000_000, n),
                "adv_usd": rng.uniform(30e6, 900e6),
                "avg_spread_pct": rng.uniform(0.01, 0.06),
                "sector": sector,
                "delisted": delisted,
            })
            frames.append(df)

    return pd.concat(frames, ignore_index=True)


def main() -> Path:
    data = generate()
    store = Store()
    path = store.parquet_dir / "mock_bars_daily.parquet"
    data.to_parquet(path)
    print(f"wrote {len(data):,} rows, {data['symbol'].nunique()} symbols, "
          f"{data['date'].min():%Y-%m-%d} -> {data['date'].max():%Y-%m-%d}")
    print(f"delisted symbols included: "
          f"{sorted(data.loc[data['delisted'], 'symbol'].unique())}")
    print(f"-> {path}")
    return path


if __name__ == "__main__":
    main()
