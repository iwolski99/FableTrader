"""Edge Decay Monitor.

After a strategy passes backtest validation it runs a 90-day paper trade.
If the paper Sharpe falls below 50% of the backtest Sharpe, the strategy is
auto-retired and a post-mortem is written to research/dead_strategies/.
"""

from __future__ import annotations

import time
from datetime import datetime
from pathlib import Path

import pandas as pd

from core.config import load_config, project_path
from core.journal import Journal
from data.store import Store
from research.backtest import annualized_sharpe, max_drawdown


class EdgeDecayMonitor:
    def __init__(self, store: Store | None = None):
        self.cfg = load_config()["edge_decay"]
        self.store = store or Store()
        self.journal = Journal()

    def check(self, strategy: str, paper_daily_returns: pd.Series,
              backtest_sharpe: float) -> dict:
        """Evaluate a strategy's live/paper edge against its backtest.

        Returns a verdict dict; on failure the strategy is retired in the
        store and a post-mortem file is generated.
        """
        paper_sharpe = annualized_sharpe(paper_daily_returns)
        threshold = self.cfg["min_live_to_backtest_sharpe_ratio"] * backtest_sharpe
        days_elapsed = len(paper_daily_returns)
        verdict = {
            "strategy": strategy,
            "paper_days": days_elapsed,
            "paper_sharpe": round(paper_sharpe, 3),
            "backtest_sharpe": round(backtest_sharpe, 3),
            "retire_threshold": round(threshold, 3),
            "retired": False,
        }

        self.store.upsert_strategy_status(
            strategy, state="PAPER",
            backtest_sharpe=backtest_sharpe, paper_sharpe=paper_sharpe)

        # Only judge once enough paper history exists; a 5-day Sharpe is noise.
        if days_elapsed < self.cfg["paper_trade_days"]:
            verdict["status"] = "OBSERVING"
            return verdict

        if paper_sharpe < threshold:
            verdict["retired"] = True
            verdict["status"] = "RETIRED"
            self.store.upsert_strategy_status(strategy, state="RETIRED")
            path = self._write_post_mortem(strategy, paper_daily_returns,
                                           paper_sharpe, backtest_sharpe)
            verdict["post_mortem"] = str(path)
            self.journal.system_event(
                "CRITICAL", "strategy_auto_retired",
                strategy=strategy, paper_sharpe=paper_sharpe,
                backtest_sharpe=backtest_sharpe, post_mortem=str(path))
        else:
            verdict["status"] = "VALIDATED"
        return verdict

    def _write_post_mortem(self, strategy: str, returns: pd.Series,
                           paper_sharpe: float, backtest_sharpe: float) -> Path:
        out_dir = project_path(self.cfg["post_mortem_dir"])
        out_dir.mkdir(parents=True, exist_ok=True)
        stamp = datetime.utcnow().strftime("%Y%m%d")
        path = out_dir / f"{stamp}_{strategy}_post_mortem.md"
        path.write_text(f"""# Post-Mortem: {strategy}

**Retired:** {datetime.utcnow().isoformat()}Z (automatic — edge decay)

## Trigger
Paper Sharpe **{paper_sharpe:.2f}** fell below 50% of backtest Sharpe
**{backtest_sharpe:.2f}** after {len(returns)} paper-trading days.

## Paper period stats
- Total return: {(1 + returns.fillna(0)).prod() - 1:.2%}
- Max drawdown: {max_drawdown(returns):.2%}
- Hit rate: {(returns > 0).mean():.1%}

## Mandatory questions (fill in before proposing any successor strategy)
1. Was the backtest edge real, or an artifact (costs underestimated,
   lookahead, regime-specific sample)?
2. Did market structure change during the paper window (vol regime, borrow
   availability, spread widening)?
3. Was capacity the issue — did our own footprint move the spread?
4. What single falsifiable test would have caught this before paper trading?

## Verdict
_(human to complete)_
""")
        return path
