"""Universe Builder — liquid US equities only.

Filters (from config.yaml `universe:` section):
    * price >= $5
    * 20-day average daily dollar volume >= $20M
    * average bid/ask spread <= 0.15%
    * borrowable via broker API (hard-to-borrow names are excluded outright:
      we will not short anything we can't borrow reliably)

Input is a DataFrame with one row per symbol:
    symbol, price, adv_usd, avg_spread_pct, sector, [delisted], [borrowable]
"""

from __future__ import annotations

from typing import Callable

import pandas as pd

from core.config import load_config

REQUIRED_COLUMNS = {"symbol", "price", "adv_usd", "avg_spread_pct", "sector"}


def build_universe(
    snapshot: pd.DataFrame,
    borrow_check: Callable[[str], bool] | None = None,
) -> pd.DataFrame:
    """Return the tradable universe with per-filter audit columns.

    `borrow_check(symbol) -> bool` should hit the broker's borrow API.
    If not supplied, a `borrowable` column must exist in the snapshot.
    """
    cfg = load_config()["universe"]
    missing = REQUIRED_COLUMNS - set(snapshot.columns)
    if missing:
        raise ValueError(f"universe snapshot missing columns: {sorted(missing)}")

    df = snapshot.copy()
    df["pass_price"] = df["price"] >= cfg["min_price"]
    df["pass_adv"] = df["adv_usd"] >= cfg["min_adv_usd"]
    df["pass_spread"] = df["avg_spread_pct"] <= cfg["max_avg_spread_pct"]

    if cfg["exclude_hard_to_borrow"]:
        if borrow_check is not None:
            df["pass_borrow"] = df["symbol"].map(borrow_check)
        elif "borrowable" in df.columns:
            df["pass_borrow"] = df["borrowable"].astype(bool)
        else:
            raise ValueError(
                "exclude_hard_to_borrow is on but no borrow_check callable "
                "and no 'borrowable' column supplied"
            )
    else:
        df["pass_borrow"] = True

    df["eligible"] = (
        df["pass_price"] & df["pass_adv"] & df["pass_spread"] & df["pass_borrow"]
    )
    return df


def eligible_symbols(snapshot: pd.DataFrame, **kwargs) -> list[str]:
    df = build_universe(snapshot, **kwargs)
    return df.loc[df["eligible"], "symbol"].tolist()
