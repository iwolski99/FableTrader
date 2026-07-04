"""Pairs Trading (Statistical Arbitrage) — the single active Phase 1 strategy.

Pipeline per decision date:
    1. Within each sector, test candidate pairs for cointegration
       (Engle-Granger, p < 0.05).
    2. Estimate the hedge ratio with a Kalman filter (time-varying beta).
    3. Filters: spread half-life < 5 days AND combined ADV > $50M.
    4. Enter at |z| >= entry_z (2.0), exit at |z| <= exit_z (1.5) or after
       max_holding_days (10), whichever comes first.
    5. Hedge ratio is re-estimated every `hedge_rebalance_bars` (5) bars or
       whenever the Kalman gain drops below `kalman.min_gain`.
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from statsmodels.tsa.stattools import adfuller, coint

from strategies.base import Strategy


class KalmanHedgeRatio:
    """1-D Kalman filter tracking beta in  y_t = beta_t * x_t + eps."""

    def __init__(self, delta: float = 1e-4, r: float = 1e-3):
        self.q = delta / (1.0 - delta)   # process noise
        self.r = r                        # observation noise
        self.beta = 0.0
        self.p = 1.0
        self.last_gain = 1.0
        self.initialized = False

    def update(self, x: float, y: float) -> float:
        if not self.initialized:
            self.beta = y / x if x != 0 else 0.0
            self.initialized = True
            return self.beta
        p_pred = self.p + self.q
        innovation = y - self.beta * x
        s = x * p_pred * x + self.r
        gain = p_pred * x / s
        self.beta += gain * innovation
        self.p = (1.0 - gain * x) * p_pred
        self.last_gain = abs(gain)
        return self.beta


def spread_half_life(spread: pd.Series) -> float:
    """Half-life of mean reversion via AR(1) / OU approximation."""
    s = spread.dropna()
    if len(s) < 30:
        return float("inf")
    lag = s.shift(1).dropna()
    ds = (s - s.shift(1)).dropna()
    lag, ds = lag.align(ds, join="inner")
    x = np.column_stack([np.ones(len(lag)), lag.to_numpy()])
    beta, *_ = np.linalg.lstsq(x, ds.to_numpy(), rcond=None)
    k = beta[1]
    if k >= 0:
        return float("inf")  # not mean-reverting
    return float(-np.log(2.0) / k)


@dataclass
class OpenPair:
    sym_y: str
    sym_x: str
    direction: int              # +1 long spread (long y / short x), -1 short
    weight_y: float
    weight_x: float
    bars_held: int = 0
    kalman: KalmanHedgeRatio = field(default_factory=KalmanHedgeRatio)


class PairsTradingStrategy(Strategy):
    name = "pairs_trading"

    def __init__(self, params: dict):
        super().__init__(params)
        self.open_pairs: dict[tuple[str, str], OpenPair] = {}
        self.per_pair_weight = 0.10   # gross weight per leg pair pre risk-engine
        self.max_pairs = 5

    # ------------------------------------------------------------------ #
    def target_weights(self, history: pd.DataFrame,
                       current_weights: dict[str, float]) -> dict[str, float]:
        p = self.params
        closes = history.pivot_table(index="date", columns="symbol",
                                     values="close")
        if len(closes) < 60:
            return {}
        adv = history.groupby("symbol")["adv_usd"].last()
        sectors = history.groupby("symbol")["sector"].last()

        weights: dict[str, float] = {}

        # ---- manage open pairs: exits, holding clock, hedge rebalance ----
        for key, pair in list(self.open_pairs.items()):
            pair.bars_held += 1
            z, beta = self._pair_z(closes, pair)
            expired = pair.bars_held >= p["max_holding_days"]
            converged = z is not None and abs(z) <= p["exit_z"]
            if z is None or expired or converged:
                del self.open_pairs[key]
                continue
            # Rebalance hedge ratio every N bars or on low Kalman gain.
            if (pair.bars_held % p["hedge_rebalance_bars"] == 0
                    or pair.kalman.last_gain < p["kalman"]["min_gain"]):
                pair.weight_y = pair.direction * self.per_pair_weight
                pair.weight_x = -pair.direction * self.per_pair_weight * np.sign(beta)
            weights[pair.sym_y] = weights.get(pair.sym_y, 0.0) + pair.weight_y
            weights[pair.sym_x] = weights.get(pair.sym_x, 0.0) + pair.weight_x

        # ---- scan for new entries ----
        if len(self.open_pairs) < self.max_pairs:
            for sym_y, sym_x in self._candidate_pairs(closes, sectors, adv):
                if len(self.open_pairs) >= self.max_pairs:
                    break
                if (sym_y, sym_x) in self.open_pairs:
                    continue
                entry = self._evaluate_entry(closes, sym_y, sym_x)
                if entry is None:
                    continue
                self.open_pairs[(sym_y, sym_x)] = entry
                weights[entry.sym_y] = weights.get(entry.sym_y, 0.0) + entry.weight_y
                weights[entry.sym_x] = weights.get(entry.sym_x, 0.0) + entry.weight_x

        return weights

    # ------------------------------------------------------------------ #
    def _candidate_pairs(self, closes: pd.DataFrame, sectors: pd.Series,
                         adv: pd.Series):
        """Sector-scoped pairs passing the combined-ADV filter, EG-tested."""
        p = self.params
        window = closes.tail(120)
        for sector in sectors.dropna().unique():
            syms = [s for s in sectors[sectors == sector].index
                    if s in window.columns
                    and window[s].notna().sum() >= 100]
            for sym_y, sym_x in itertools.combinations(sorted(syms), 2):
                combined_adv = float(adv.get(sym_y, 0) + adv.get(sym_x, 0))
                if combined_adv < p["min_pair_combined_adv_usd"]:
                    continue
                y = window[sym_y].dropna()
                x = window[sym_x].dropna()
                y, x = y.align(x, join="inner")
                if len(y) < 100:
                    continue
                try:
                    _, pvalue, _ = coint(y, x)
                except Exception:
                    continue
                if pvalue < p["engle_granger_pvalue"]:
                    yield sym_y, sym_x

    def _evaluate_entry(self, closes: pd.DataFrame, sym_y: str,
                        sym_x: str) -> OpenPair | None:
        p = self.params
        y = closes[sym_y].tail(120).dropna()
        x = closes[sym_x].tail(120).dropna()
        y, x = y.align(x, join="inner")

        kalman = KalmanHedgeRatio(delta=p["kalman"]["delta"])
        betas = pd.Series(
            [kalman.update(xv, yv) for xv, yv in zip(x.to_numpy(), y.to_numpy())],
            index=y.index)
        spread = y - betas * x

        if spread_half_life(spread) >= p["max_half_life_days"]:
            return None

        mu, sigma = spread.tail(60).mean(), spread.tail(60).std()
        if not np.isfinite(sigma) or sigma == 0:
            return None
        z = float((spread.iloc[-1] - mu) / sigma)
        if abs(z) < p["entry_z"]:
            return None

        direction = -int(np.sign(z))  # spread rich -> short it, cheap -> long
        beta = float(betas.iloc[-1])
        return OpenPair(
            sym_y=sym_y, sym_x=sym_x, direction=direction,
            weight_y=direction * self.per_pair_weight,
            weight_x=-direction * self.per_pair_weight * float(np.sign(beta)),
            kalman=kalman,
        )

    def _pair_z(self, closes: pd.DataFrame,
                pair: OpenPair) -> tuple[float | None, float]:
        if pair.sym_y not in closes.columns or pair.sym_x not in closes.columns:
            return None, 0.0
        y = closes[pair.sym_y].tail(120).dropna()
        x = closes[pair.sym_x].tail(120).dropna()
        y, x = y.align(x, join="inner")
        if len(y) < 60:
            return None, 0.0
        beta = pair.kalman.update(float(x.iloc[-1]), float(y.iloc[-1]))
        spread = y - beta * x
        mu, sigma = spread.tail(60).mean(), spread.tail(60).std()
        if not np.isfinite(sigma) or sigma == 0:
            return None, beta
        return float((spread.iloc[-1] - mu) / sigma), beta
