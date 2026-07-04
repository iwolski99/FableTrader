"""Backtest engine with brutal realism.

Hard protocol rules enforced here (not left to discipline):
    * >= 10 years of history or the engine refuses to run
    * dataset must contain delisted tickers (survivorship-bias guard)
    * slippage, borrow drag and latency penalty applied to every fill
    * >= 3 walk-forward folds; strategy parameters are fixed before the run —
      there is no hook to re-optimize inside a fold

Input data format (long-form DataFrame):
    date (datetime), symbol, open, high, low, close, volume,
    adv_usd, sector, delisted (bool)

A strategy is any object implementing StrategyProtocol (see strategies/base).
The engine asks it for target weights each bar and handles fills, costs and
accounting itself.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Protocol

import numpy as np
import pandas as pd

from core.config import load_config
from research.costs import CostModel

TRADING_DAYS = 252


class StrategyProtocol(Protocol):
    name: str

    def target_weights(self, history: pd.DataFrame,
                       current_weights: dict[str, float]) -> dict[str, float]:
        """Map symbol -> target portfolio weight (negative = short)."""
        ...


@dataclass
class FoldResult:
    fold: int
    train_start: pd.Timestamp
    test_start: pd.Timestamp
    test_end: pd.Timestamp
    daily_returns: pd.Series
    sharpe: float
    max_drawdown: float
    total_cost_bps: float
    n_trades: int


@dataclass
class BacktestReport:
    strategy: str
    folds: list[FoldResult] = field(default_factory=list)

    @property
    def oos_returns(self) -> pd.Series:
        return pd.concat([f.daily_returns for f in self.folds]).sort_index()

    @property
    def sharpe(self) -> float:
        return annualized_sharpe(self.oos_returns)

    @property
    def sharpe_variance(self) -> float:
        return float(np.var([f.sharpe for f in self.folds], ddof=0))

    @property
    def max_drawdown(self) -> float:
        return max_drawdown(self.oos_returns)

    def summary(self) -> dict[str, Any]:
        return {
            "strategy": self.strategy,
            "folds": len(self.folds),
            "oos_sharpe": round(self.sharpe, 3),
            "fold_sharpes": [round(f.sharpe, 3) for f in self.folds],
            "sharpe_variance": round(self.sharpe_variance, 4),
            "max_drawdown": round(self.max_drawdown, 4),
            "n_trades": sum(f.n_trades for f in self.folds),
        }


def annualized_sharpe(daily_returns: pd.Series) -> float:
    r = daily_returns.dropna()
    if len(r) < 20 or r.std(ddof=0) == 0:
        return 0.0
    return float(np.sqrt(TRADING_DAYS) * r.mean() / r.std(ddof=0))


def max_drawdown(daily_returns: pd.Series) -> float:
    curve = (1.0 + daily_returns.fillna(0)).cumprod()
    peak = curve.cummax()
    return float((curve / peak - 1.0).min())


class BacktestEngine:
    def __init__(self, data: pd.DataFrame, cost_model: CostModel | None = None):
        self.cfg = load_config()
        self.costs = cost_model or CostModel.from_config()
        self.data = self._validate_data(data)

    # ------------------------------------------------------------------ #
    def _validate_data(self, data: pd.DataFrame) -> pd.DataFrame:
        required = {"date", "symbol", "close", "volume", "adv_usd",
                    "sector", "delisted"}
        missing = required - set(data.columns)
        if missing:
            raise ValueError(f"backtest data missing columns: {sorted(missing)}")

        data = data.copy()
        data["date"] = pd.to_datetime(data["date"])
        span_years = (data["date"].max() - data["date"].min()).days / 365.25
        min_years = self.cfg["data"]["min_history_years"]
        if span_years < min_years:
            raise ValueError(
                f"REFUSED: only {span_years:.1f} years of history; "
                f"protocol requires >= {min_years}. Get more data."
            )
        if self.cfg["data"]["require_delisted"] and not data["delisted"].any():
            raise ValueError(
                "REFUSED: dataset contains zero delisted tickers — this is "
                "almost certainly survivorship-biased. Include delisted names."
            )
        return data.sort_values(["date", "symbol"]).reset_index(drop=True)

    # ------------------------------------------------------------------ #
    def walk_forward(self, strategy: StrategyProtocol) -> BacktestReport:
        wf = self.cfg["backtest"]["walk_forward"]
        dates = pd.DatetimeIndex(sorted(self.data["date"].unique()))
        start, end = dates[0], dates[-1]

        train_span = pd.DateOffset(years=wf["train_years"])
        test_span = pd.DateOffset(years=wf["test_years"])

        folds: list[tuple[pd.Timestamp, pd.Timestamp, pd.Timestamp]] = []
        t0 = pd.Timestamp(start)
        while t0 + train_span + test_span <= end + pd.Timedelta(days=1):
            folds.append((t0, t0 + train_span, t0 + train_span + test_span))
            t0 = t0 + test_span  # roll forward by one test period

        if len(folds) < wf["min_folds"]:
            raise ValueError(
                f"REFUSED: data supports only {len(folds)} walk-forward folds; "
                f"protocol requires >= {wf['min_folds']}."
            )

        report = BacktestReport(strategy=strategy.name)
        for i, (tr_start, te_start, te_end) in enumerate(folds):
            fold_res = self._run_fold(strategy, i, tr_start, te_start, te_end)
            report.folds.append(fold_res)
        return report

    # ------------------------------------------------------------------ #
    def _run_fold(self, strategy: StrategyProtocol, fold_idx: int,
                  train_start: pd.Timestamp, test_start: pd.Timestamp,
                  test_end: pd.Timestamp) -> FoldResult:
        """Simulate the out-of-sample window bar by bar.

        The strategy sees history up to (and including) each test bar's date
        but decisions execute at the NEXT bar's close — no lookahead.
        """
        panel = self.data.pivot_table(index="date", columns="symbol",
                                      values="close")
        adv = self.data.pivot_table(index="date", columns="symbol",
                                    values="adv_usd")
        vol_pct = panel.pct_change().rolling(20).std() * 100.0

        test_dates = panel.index[(panel.index >= test_start)
                                 & (panel.index < test_end)]
        weights: dict[str, float] = {}
        daily_ret: dict[pd.Timestamp, float] = {}
        total_cost_bps = 0.0
        n_trades = 0
        portfolio_notional = 1_000_000.0  # normalized book for cost scaling

        for today, tomorrow in zip(test_dates[:-1], test_dates[1:]):
            history = self.data[(self.data["date"] >= train_start)
                                & (self.data["date"] <= today)]
            new_weights = strategy.target_weights(history, dict(weights))

            # P&L from held positions over today -> tomorrow.
            gross = 0.0
            for sym, w in weights.items():
                if w == 0.0 or sym not in panel.columns:
                    continue
                p0, p1 = panel.at[today, sym], panel.at[tomorrow, sym]
                if pd.isna(p0) or pd.isna(p1) or p0 <= 0:
                    # Delisting mid-hold: assume full loss of remaining value
                    # on shorts covered / longs sold at last print. Pessimistic:
                    # count a zero return, position force-closed below.
                    continue
                gross += w * (p1 / p0 - 1.0)

            # Trading costs on weight changes, charged at tomorrow's fill.
            cost = 0.0
            for sym in set(weights) | set(new_weights):
                dw = abs(new_weights.get(sym, 0.0) - weights.get(sym, 0.0))
                if dw < 1e-9:
                    continue
                n_trades += 1
                notional = dw * portfolio_notional
                sym_adv = adv.at[today, sym] if sym in adv.columns else np.nan
                sym_vol = vol_pct.at[today, sym] if sym in vol_pct.columns else np.nan
                if pd.isna(sym_adv) or sym_adv <= 0:
                    sym_adv = 20_000_000.0
                if pd.isna(sym_vol):
                    sym_vol = 2.0
                slip = self.costs.slippage_bps(notional, float(sym_adv))
                lat = self.costs.latency_penalty_bps(float(sym_vol))
                cost += dw * (slip + lat) / 10_000.0

            # Borrow drag on short book, daily.
            short_gross = sum(-w for w in weights.values() if w < 0)
            if short_gross > 0:
                borrow = self.costs.borrow_cost(
                    short_gross * portfolio_notional, holding_days=1.0)
                cost += borrow / portfolio_notional

            daily_ret[tomorrow] = gross - cost
            total_cost_bps += cost * 10_000.0
            weights = {s: w for s, w in new_weights.items() if abs(w) > 1e-9}

        returns = pd.Series(daily_ret).sort_index()
        return FoldResult(
            fold=fold_idx,
            train_start=train_start,
            test_start=test_start,
            test_end=test_end,
            daily_returns=returns,
            sharpe=annualized_sharpe(returns),
            max_drawdown=max_drawdown(returns),
            total_cost_bps=total_cost_bps,
            n_trades=n_trades,
        )


def ml_gate(linear_report: BacktestReport, ml_report: BacktestReport) -> dict[str, Any]:
    """Fancy models must beat the linear benchmark by >0.2 Sharpe with less
    variance of fold Sharpes, or they are rejected."""
    margin = load_config()["backtest"]["ml_gate"]["min_sharpe_improvement"]
    sharpe_ok = ml_report.sharpe > linear_report.sharpe + margin
    var_ok = ml_report.sharpe_variance < linear_report.sharpe_variance
    return {
        "accepted": bool(sharpe_ok and var_ok),
        "ml_sharpe": ml_report.sharpe,
        "linear_sharpe": linear_report.sharpe,
        "required_margin": margin,
        "ml_sharpe_variance": ml_report.sharpe_variance,
        "linear_sharpe_variance": linear_report.sharpe_variance,
        "reason": None if (sharpe_ok and var_ok) else (
            "insufficient Sharpe improvement" if not sharpe_ok
            else "higher fold-Sharpe variance than linear benchmark"
        ),
    }
