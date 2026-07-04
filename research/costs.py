"""Friction model shared by the backtester and the live cost filter.

All costs are deliberately pessimistic ("brutal realism"):
    * slippage: 3bps base + 5bps per 1% of ADV traded
    * borrow: 2-4% annualized drag on short notional
    * latency: 150ms fill delay on market orders, modeled as adverse drift
"""

from __future__ import annotations

from dataclasses import dataclass

from core.config import load_config


@dataclass(frozen=True)
class CostModel:
    slippage_base_bps: float
    slippage_per_pct_adv_bps: float
    borrow_annual_pct_min: float
    borrow_annual_pct_max: float
    latency_ms: float

    @classmethod
    def from_config(cls) -> "CostModel":
        bt = load_config()["backtest"]
        return cls(
            slippage_base_bps=bt["slippage_base_bps"],
            slippage_per_pct_adv_bps=bt["slippage_per_pct_adv_bps"],
            borrow_annual_pct_min=bt["borrow_cost_annual_pct_min"],
            borrow_annual_pct_max=bt["borrow_cost_annual_pct_max"],
            latency_ms=bt["latency_ms"],
        )

    # ------------------------------------------------------------------ #
    def slippage_bps(self, trade_notional: float, adv_usd: float) -> float:
        """3bps base + 5bps per 1% of ADV traded."""
        if adv_usd <= 0:
            raise ValueError("adv_usd must be positive")
        pct_of_adv = 100.0 * trade_notional / adv_usd
        return self.slippage_base_bps + self.slippage_per_pct_adv_bps * pct_of_adv

    def borrow_cost(self, short_notional: float, holding_days: float,
                    hard_to_borrow_score: float = 0.0) -> float:
        """Annualized 2-4% drag prorated to the holding period.

        `hard_to_borrow_score` in [0, 1] interpolates between the cheap and
        expensive end of the borrow band.
        """
        rate = (
            self.borrow_annual_pct_min
            + (self.borrow_annual_pct_max - self.borrow_annual_pct_min)
            * min(max(hard_to_borrow_score, 0.0), 1.0)
        ) / 100.0
        return abs(short_notional) * rate * holding_days / 252.0

    def latency_penalty_bps(self, daily_vol_pct: float) -> float:
        """Adverse-selection cost of a 150ms fill delay.

        Scales intraday volatility to the latency window (sqrt-time) and
        assumes the full one-sided move goes against us — pessimistic by
        construction. daily_vol_pct is the daily return stdev in percent.
        """
        ms_per_session = 6.5 * 3600 * 1000.0
        frac = self.latency_ms / ms_per_session
        return daily_vol_pct * 100.0 * (frac ** 0.5)  # pct -> bps

    def round_trip_bps(self, trade_notional: float, adv_usd: float,
                       daily_vol_pct: float, is_short: bool = False,
                       holding_days: float = 1.0) -> float:
        """Total expected friction in bps for entry + exit."""
        one_way = self.slippage_bps(trade_notional, adv_usd) \
            + self.latency_penalty_bps(daily_vol_pct)
        total = 2.0 * one_way
        if is_short and trade_notional > 0:
            borrow = self.borrow_cost(trade_notional, holding_days)
            total += 10_000.0 * borrow / trade_notional
        return total
