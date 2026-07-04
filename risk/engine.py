"""Risk Engine — every order passes through here, no exceptions.

Order of checks (fail-fast, each veto is journaled):
    0. Kill switch engaged? -> reject everything.
    1. Liquidity Guard: real-time spread <= 5bps AND ADV >= $20M.
    2. Transaction Cost Filter: expected edge >= 3x all-in friction.
    3. Position Sizing: half-Kelly, capped at 2% portfolio heat,
       10% annual vol target (scale all books -20% if realized vol >= 12%).

Ongoing supervision:
    * ATR(14) * 2.5 trailing stops, time stop at 2x expected holding period.
    * Kill switches: 6% daily DD -> liquidate + manual reset;
      4 consecutive losers -> size halved for 48h;
      |beta drift| > 0.3 -> halt.

All thresholds come from the frozen `risk` config section — this module
cannot loosen them at runtime (MappingProxyType raises on mutation).
"""

from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np
import pandas as pd

from core.config import risk_params
from core.journal import Decision, Journal
from data.store import Store
from research.costs import CostModel


@dataclass
class Quote:
    symbol: str
    bid: float
    ask: float
    adv_usd: float
    daily_vol_pct: float = 2.0

    @property
    def mid(self) -> float:
        return (self.bid + self.ask) / 2.0

    @property
    def spread_bps(self) -> float:
        if self.mid <= 0:
            return float("inf")
        return 10_000.0 * (self.ask - self.bid) / self.mid


@dataclass
class OrderRequest:
    strategy: str
    symbol: str
    side: str                 # LONG | SHORT
    signal: str
    expected_edge_bps: float
    win_prob: float           # strategy's estimated hit rate for Kelly
    win_loss_ratio: float     # avg win / avg loss
    regime: str
    holding_days: float = 5.0


@dataclass
class RiskVerdict:
    approved: bool
    reason: str
    quantity: float = 0.0
    notional: float = 0.0
    heat: float = 0.0
    friction_bps: float = 0.0


class RiskEngine:
    def __init__(self, store: Store | None = None,
                 journal: Journal | None = None):
        self.rp = risk_params()          # frozen mapping — cannot be mutated
        self.store = store or Store()
        self.journal = journal or Journal()
        self.costs = CostModel.from_config()
        self._loser_cooldown_until: float = 0.0

    # ================================================================== #
    # Pre-trade gauntlet
    # ================================================================== #
    def evaluate_order(self, order: OrderRequest, quote: Quote,
                       portfolio_equity: float,
                       realized_vol_annual: float) -> RiskVerdict:
        verdict = self._evaluate(order, quote, portfolio_equity,
                                 realized_vol_annual)
        self.journal.record(Decision(
            strategy=order.strategy,
            symbol=order.symbol,
            action=("ENTER_" + order.side) if verdict.approved else "VETO",
            signal=order.signal,
            expected_edge_bps=order.expected_edge_bps,
            expected_friction_bps=verdict.friction_bps,
            risk_contribution_pct=100.0 * verdict.heat,
            liquidity_check="PASS" if verdict.approved
            or not verdict.reason.startswith("liquidity") else
            f"FAIL:{verdict.reason}",
            regime=order.regime,
            quantity=verdict.quantity,
            price=quote.mid,
            vetoed_by=None if verdict.approved else verdict.reason,
        ))
        return verdict

    def _evaluate(self, order: OrderRequest, quote: Quote,
                  portfolio_equity: float,
                  realized_vol_annual: float) -> RiskVerdict:
        # 0. Kill switch --------------------------------------------------
        ks = self.store.kill_switch_state()
        if ks["engaged"]:
            return RiskVerdict(False, f"kill_switch_engaged:{ks['reason']}")

        # 1. Liquidity Guard ----------------------------------------------
        lg = self.rp["liquidity_guard"]
        if quote.spread_bps > lg["max_spread_bps"]:
            return RiskVerdict(
                False, f"liquidity:spread {quote.spread_bps:.1f}bps > "
                       f"{lg['max_spread_bps']}bps")
        if quote.adv_usd < lg["min_adv_usd"]:
            return RiskVerdict(
                False, f"liquidity:ADV ${quote.adv_usd/1e6:.1f}M < "
                       f"${lg['min_adv_usd']/1e6:.0f}M")

        # 3a. Size first (friction depends on notional) ---------------------
        sizing = self.rp["sizing"]
        kelly = self._half_kelly(order.win_prob, order.win_loss_ratio)
        heat = min(kelly, sizing["max_heat_per_position"])
        if heat <= 0:
            return RiskVerdict(False, "sizing:non-positive Kelly fraction")

        # Volatility targeting: scale toward 10% target; hard -20% de-risk
        # when realized vol breaches the 12% ceiling.
        if realized_vol_annual > 0:
            heat *= min(1.0, sizing["vol_target_annual"] / realized_vol_annual)
        if realized_vol_annual >= sizing["vol_ceiling_annual"]:
            heat *= (1.0 - sizing["vol_breach_scale_down"])

        # Consecutive-loser cooldown halves size for 48h.
        if time.time() < self._loser_cooldown_until:
            heat *= self.rp["kill_switches"]["loser_size_reduction"]

        notional = heat * portfolio_equity
        quantity = notional / quote.mid if quote.mid > 0 else 0.0

        # 2. Transaction Cost Filter ----------------------------------------
        friction_bps = self.costs.round_trip_bps(
            notional, quote.adv_usd, quote.daily_vol_pct,
            is_short=(order.side == "SHORT"),
            holding_days=order.holding_days)
        cf = self.rp["cost_filter"]
        if order.expected_edge_bps < cf["min_edge_to_friction"] * friction_bps:
            return RiskVerdict(
                False,
                f"cost_filter:edge {order.expected_edge_bps:.1f}bps < "
                f"{cf['min_edge_to_friction']:.0f}x friction "
                f"{friction_bps:.1f}bps",
                friction_bps=friction_bps)

        return RiskVerdict(True, "approved", quantity=quantity,
                           notional=notional, heat=heat,
                           friction_bps=friction_bps)

    @staticmethod
    def _half_kelly(win_prob: float, win_loss_ratio: float) -> float:
        if win_loss_ratio <= 0:
            return 0.0
        kelly = win_prob - (1.0 - win_prob) / win_loss_ratio
        return max(0.0, kelly / 2.0)

    # ================================================================== #
    # Stops
    # ================================================================== #
    def atr_stop_level(self, bars: pd.DataFrame, side: str,
                       entry_price: float) -> float:
        """ATR(14) * 2.5 trailing stop. bars: columns high, low, close."""
        st = self.rp["stops"]
        period = st["atr_period"]
        h, l, c = bars["high"], bars["low"], bars["close"]
        prev_c = c.shift(1)
        tr = pd.concat([h - l, (h - prev_c).abs(), (l - prev_c).abs()],
                       axis=1).max(axis=1)
        atr = float(tr.rolling(period).mean().iloc[-1])
        offset = st["atr_multiple"] * atr
        if side == "LONG":
            high_water = float(c.iloc[-1]) if len(c) else entry_price
            return max(entry_price, high_water) - offset
        low_water = float(c.iloc[-1]) if len(c) else entry_price
        return min(entry_price, low_water) + offset

    def time_stop_hit(self, opened_ts: float, expected_holding_days: float,
                      unrealized_pnl: float) -> bool:
        st = self.rp["stops"]
        age_days = (time.time() - opened_ts) / 86_400.0
        return (age_days > st["time_stop_multiple"] * expected_holding_days
                and unrealized_pnl <= 0)

    # ================================================================== #
    # Kill switches
    # ================================================================== #
    def check_kill_switches(self, daily_pnl_pct: float,
                            recent_trade_pnls: list[float],
                            beta_drift: float) -> list[str]:
        """Run all kill-switch checks; returns the list of triggered actions."""
        ks = self.rp["kill_switches"]
        triggered: list[str] = []

        if daily_pnl_pct <= -ks["daily_drawdown_liquidate"]:
            self.store.engage_kill_switch(
                f"daily drawdown {daily_pnl_pct:.1%} breached "
                f"-{ks['daily_drawdown_liquidate']:.0%} — liquidate all, "
                f"manual reset required",
                requires_manual_reset=True)
            self.journal.system_event(
                "CRITICAL", "kill_switch_daily_drawdown",
                daily_pnl_pct=daily_pnl_pct)
            triggered.append("LIQUIDATE_ALL")

        n = ks["consecutive_losers"]
        if len(recent_trade_pnls) >= n and all(p < 0 for p in recent_trade_pnls[-n:]):
            self._loser_cooldown_until = time.time() \
                + ks["loser_cooldown_hours"] * 3600.0
            self.journal.system_event(
                "WARNING", "kill_switch_consecutive_losers",
                losers=n, size_reduction=ks["loser_size_reduction"],
                cooldown_hours=ks["loser_cooldown_hours"])
            triggered.append("REDUCE_SIZE_50PCT_48H")

        if abs(beta_drift) > ks["max_abs_beta_drift"]:
            self.store.engage_kill_switch(
                f"beta drift {beta_drift:+.2f} exceeds "
                f"±{ks['max_abs_beta_drift']} — recalibrate or halt",
                requires_manual_reset=True)
            self.journal.system_event(
                "CRITICAL", "kill_switch_beta_drift", beta_drift=beta_drift)
            triggered.append("HALT_BETA_DRIFT")

        return triggered
