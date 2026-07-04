"""Structured JSON decision journal.

Every trade decision — taken or vetoed — is appended as one JSON object per
line to logs/decisions.jsonl and mirrored into SQLite. Each record is
human-readable and carries the full context required by the platform spec:

    signal, expected edge, risk contribution, liquidity check pass/fail,
    and regime classification.
"""

from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from core.config import load_config, project_path


@dataclass
class Decision:
    strategy: str
    symbol: str                      # "AAPL" or "AAPL/MSFT" for a pair
    action: str                      # ENTER_LONG | ENTER_SHORT | EXIT | VETO | HOLD
    signal: str                      # human-readable signal description
    expected_edge_bps: float
    expected_friction_bps: float
    risk_contribution_pct: float     # share of portfolio heat this position adds
    liquidity_check: str             # PASS | FAIL:<reason>
    regime: str                      # e.g. "low_vol_trending", "high_vol"
    quantity: float = 0.0
    price: float | None = None
    vetoed_by: str | None = None     # which guard vetoed, if any
    extra: dict[str, Any] = field(default_factory=dict)
    ts: float = field(default_factory=time.time)

    def to_json(self) -> str:
        d = asdict(self)
        d["ts_iso"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(self.ts))
        return json.dumps(d, sort_keys=True, default=str)


class Journal:
    """Append-only JSONL journal with SQLite mirror."""

    def __init__(self, log_dir: Path | None = None):
        cfg = load_config()
        self.log_dir = log_dir or project_path(cfg["data"]["log_dir"])
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self.decisions_path = self.log_dir / "decisions.jsonl"
        self.system_path = self.log_dir / "system.jsonl"

    def record(self, decision: Decision) -> None:
        line = decision.to_json()
        with open(self.decisions_path, "a") as fh:
            fh.write(line + "\n")
        # Mirror into SQLite for dashboard querying.
        from data.store import Store
        Store().insert_decision(decision)

    def system_event(self, level: str, event: str, **details: Any) -> None:
        rec = {
            "ts": time.time(),
            "ts_iso": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "level": level,
            "event": event,
            **details,
        }
        with open(self.system_path, "a") as fh:
            fh.write(json.dumps(rec, sort_keys=True, default=str) + "\n")

    def tail(self, path: Path, n: int = 200) -> list[dict[str, Any]]:
        if not path.exists():
            return []
        with open(path) as fh:
            lines = fh.readlines()[-n:]
        out = []
        for line in lines:
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError:
                continue
        return out

    def tail_decisions(self, n: int = 200) -> list[dict[str, Any]]:
        return self.tail(self.decisions_path, n)

    def tail_system(self, n: int = 200) -> list[dict[str, Any]]:
        return self.tail(self.system_path, n)
