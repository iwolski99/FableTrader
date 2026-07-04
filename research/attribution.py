"""Attribution Report.

Every strategy must report:
    * P&L attribution by factor: momentum, carry, mean reversion, specific alpha
    * max consecutive losses
    * average holding period

Factor attribution regresses strategy daily returns on supplied factor
return series; the intercept (plus residual) is "specific alpha".
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

FACTORS = ("momentum", "carry", "mean_reversion")


def max_consecutive_losses(trade_pnls: pd.Series) -> int:
    worst = run = 0
    for pnl in trade_pnls:
        run = run + 1 if pnl < 0 else 0
        worst = max(worst, run)
    return worst


def average_holding_period_days(trades: pd.DataFrame) -> float:
    """Expects trades with ts_open / ts_close epoch columns (Store schema)."""
    closed = trades.dropna(subset=["ts_close"])
    if closed.empty:
        return float("nan")
    return float(((closed["ts_close"] - closed["ts_open"]) / 86_400.0).mean())


def factor_attribution(strategy_returns: pd.Series,
                       factor_returns: pd.DataFrame) -> dict[str, float]:
    """OLS decomposition of P&L into factor contributions + specific alpha.

    factor_returns columns must be a subset of FACTORS, aligned on date.
    Returns each factor's contribution to total P&L (in return units).
    """
    aligned = pd.concat([strategy_returns.rename("strat"), factor_returns],
                        axis=1, join="inner").dropna()
    if len(aligned) < 30:
        return {f: float("nan") for f in (*factor_returns.columns, "specific_alpha")}

    y = aligned["strat"].to_numpy()
    X = np.column_stack([np.ones(len(aligned)),
                         aligned[factor_returns.columns].to_numpy()])
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)

    out: dict[str, float] = {}
    explained = 0.0
    for i, fac in enumerate(factor_returns.columns, start=1):
        contrib = float(beta[i] * aligned[fac].sum())
        out[fac] = contrib
        explained += contrib
    out["specific_alpha"] = float(y.sum() - explained)
    return out


def build_report(strategy: str,
                 daily_returns: pd.Series,
                 trades: pd.DataFrame,
                 factor_returns: pd.DataFrame) -> dict[str, Any]:
    from research.backtest import annualized_sharpe, max_drawdown

    pnls = trades["pnl"].dropna() if "pnl" in trades else pd.Series(dtype=float)
    return {
        "strategy": strategy,
        "sharpe": round(annualized_sharpe(daily_returns), 3),
        "max_drawdown": round(max_drawdown(daily_returns), 4),
        "pnl_attribution": {
            k: round(v, 6) for k, v in
            factor_attribution(daily_returns, factor_returns).items()
        },
        "max_consecutive_losses": max_consecutive_losses(pnls),
        "avg_holding_period_days": round(average_holding_period_days(trades), 2)
        if not trades.empty else None,
        "n_trades": int(len(pnls)),
        "hit_rate": round(float((pnls > 0).mean()), 3) if len(pnls) else None,
    }
