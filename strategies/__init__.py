"""Strategy registry. Only strategies enabled in config.yaml are loaded."""

from __future__ import annotations

from core.config import load_config


def load_active_strategy():
    """Instantiate the single enabled strategy (config enforces exactly one)."""
    cfg = load_config()
    for name, scfg in cfg["strategies"].items():
        if isinstance(scfg, dict) and scfg.get("enabled", False):
            if name == "pairs_trading":
                from strategies.pairs_trading import PairsTradingStrategy
                return PairsTradingStrategy(scfg)
            if name == "momentum_fscore":
                from strategies.momentum_fscore import MomentumFScoreStrategy
                return MomentumFScoreStrategy(scfg)
            raise ValueError(
                f"strategy {name!r} is enabled but has no implementation "
                f"registered (Phase 2 modules stay disabled)"
            )
    raise ValueError("no strategy enabled")  # unreachable: config validates
