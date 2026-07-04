"""Configuration loader.

Loads config.yaml once and deep-freezes the `risk` section so that no code
path can loosen risk limits while the process is running. Changing risk
parameters requires editing config.yaml and restarting the bot.
"""

from __future__ import annotations

import copy
from pathlib import Path
from types import MappingProxyType
from typing import Any, Mapping

import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CONFIG_PATH = PROJECT_ROOT / "config.yaml"

_cached: dict[str, Any] | None = None


def _deep_freeze(obj: Any) -> Any:
    """Recursively convert dicts to read-only mappings and lists to tuples."""
    if isinstance(obj, dict):
        return MappingProxyType({k: _deep_freeze(v) for k, v in obj.items()})
    if isinstance(obj, list):
        return tuple(_deep_freeze(v) for v in obj)
    return obj


def load_config(path: Path | None = None, *, reload: bool = False) -> dict[str, Any]:
    """Load config.yaml. The `risk` section is returned deep-frozen."""
    global _cached
    if _cached is not None and not reload and path is None:
        return _cached

    cfg_path = path or CONFIG_PATH
    with open(cfg_path) as fh:
        raw = yaml.safe_load(fh)

    _validate(raw)
    raw["risk"] = _deep_freeze(raw["risk"])
    if path is None:
        _cached = raw
    return raw


def risk_params(cfg: Mapping[str, Any] | None = None) -> Mapping[str, Any]:
    """The immutable risk section. Attempts to mutate raise TypeError."""
    cfg = cfg or load_config()
    return cfg["risk"]


def enabled_strategies(cfg: Mapping[str, Any] | None = None) -> list[str]:
    cfg = cfg or load_config()
    return [
        name
        for name, scfg in cfg["strategies"].items()
        if isinstance(scfg, dict) and scfg.get("enabled", False)
    ]


def _validate(cfg: dict[str, Any]) -> None:
    for section in ("data", "universe", "backtest", "risk", "strategies"):
        if section not in cfg:
            raise ValueError(f"config.yaml missing required section: {section!r}")

    active = [
        n for n, s in cfg["strategies"].items()
        if isinstance(s, dict) and s.get("enabled", False)
    ]
    if len(active) != 1:
        raise ValueError(
            f"Exactly ONE strategy must be enabled (Phase 1 discipline); "
            f"found {len(active)}: {active}. Fix config.yaml."
        )

    wf = cfg["backtest"]["walk_forward"]
    if wf["min_folds"] < 3:
        raise ValueError("walk_forward.min_folds must be >= 3 — non-negotiable.")
    if cfg["data"]["min_history_years"] < 10:
        raise ValueError("data.min_history_years must be >= 10 — non-negotiable.")


def project_path(*parts: str) -> Path:
    """Resolve a path relative to the project root."""
    return PROJECT_ROOT.joinpath(*parts)
