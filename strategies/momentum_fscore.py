"""Momentum with Fundamental Filter — DISABLED in config.yaml (Phase 1 rule:
one strategy at a time). Implementation kept ready for the phase gate.

Rules:
    * 90-day price momentum on the top 500 liquid names.
    * Long only if F-Score > 6 AND sector momentum confirms.
    * Short only if F-Score < 3 AND sector breadth < 40%.
    * Rank by risk-adjusted momentum (momentum / realized vol).
    * Hold 5-10 names.

F-Score and sector breadth require fundamental data; `history` must carry an
`fscore` column (per symbol, per date) for this module to trade. Without it,
the strategy stays flat rather than guessing.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from strategies.base import Strategy


class MomentumFScoreStrategy(Strategy):
    name = "momentum_fscore"

    def target_weights(self, history: pd.DataFrame,
                       current_weights: dict[str, float]) -> dict[str, float]:
        p = self.params
        if "fscore" not in history.columns:
            return {}  # no fundamentals, no trades — never guess quality

        closes = history.pivot_table(index="date", columns="symbol",
                                     values="close")
        if len(closes) < p["lookback_days"] + 20:
            return {}

        adv = history.groupby("symbol")["adv_usd"].last()
        top = adv.nlargest(p["universe_top_n"]).index
        closes = closes[[c for c in closes.columns if c in top]]

        momentum = closes.iloc[-1] / closes.iloc[-p["lookback_days"]] - 1.0
        vol = closes.pct_change().tail(p["lookback_days"]).std() * np.sqrt(252)
        ram = (momentum / vol.replace(0, np.nan)).dropna()  # risk-adjusted

        fscore = history.groupby("symbol")["fscore"].last()
        sectors = history.groupby("symbol")["sector"].last()

        sector_mom = momentum.groupby(sectors).mean()
        sector_breadth = (momentum > 0).groupby(sectors).mean()

        longs = ram[
            (fscore.reindex(ram.index) >= p["long_min_fscore"])
            & (sector_mom.reindex(sectors.reindex(ram.index)).to_numpy() > 0)
        ].nlargest(p["portfolio_size_max"])

        shorts = ram[
            (fscore.reindex(ram.index) <= p["short_max_fscore"])
            & (sector_breadth.reindex(sectors.reindex(ram.index)).to_numpy()
               < p["short_max_sector_breadth"])
        ].nsmallest(p["portfolio_size_max"])

        if len(longs) + len(shorts) < p["portfolio_size_min"]:
            return {}

        weights: dict[str, float] = {}
        if len(longs):
            for sym in longs.index:
                weights[sym] = 0.5 / len(longs)
        if len(shorts):
            for sym in shorts.index:
                weights[sym] = weights.get(sym, 0.0) - 0.5 / len(shorts)
        return weights
