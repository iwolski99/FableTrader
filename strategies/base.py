"""Strategy base class."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

import pandas as pd


class Strategy(ABC):
    name: str = "base"

    def __init__(self, params: dict[str, Any]):
        self.params = dict(params)
        self.expected_holding_days: float = float(
            params.get("expected_holding_days", 5))

    @abstractmethod
    def target_weights(self, history: pd.DataFrame,
                       current_weights: dict[str, float]) -> dict[str, float]:
        """Return symbol -> target portfolio weight (negative = short).

        `history` is the long-form bar DataFrame up to and including the
        current decision date. Implementations must not peek beyond it.
        """
        raise NotImplementedError

    def classify_regime(self, history: pd.DataFrame) -> str:
        """Coarse regime tag recorded with every decision."""
        closes = history.pivot_table(index="date", columns="symbol",
                                     values="close")
        rets = closes.pct_change().mean(axis=1).dropna()
        if len(rets) < 40:
            return "insufficient_history"
        recent_vol = float(rets.tail(20).std() * (252 ** 0.5))
        trend = float(rets.tail(60).mean() * 252)
        vol_tag = "high_vol" if recent_vol > 0.20 else "low_vol"
        trend_tag = "trending" if abs(trend) > 0.10 else "rangebound"
        return f"{vol_tag}_{trend_tag}"
