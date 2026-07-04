"""Local data layer: one SQLite file + flat Parquet files. No external DB.

SQLite holds operational state (trades, decisions, equity curve, kill-switch
state, strategy status). Parquet holds bulk time series (OHLCV bars,
universe snapshots).
"""

from __future__ import annotations

import json
import sqlite3
import time
from pathlib import Path
from typing import TYPE_CHECKING, Any

import pandas as pd

from core.config import load_config, project_path

if TYPE_CHECKING:
    from core.journal import Decision

_SCHEMA = """
CREATE TABLE IF NOT EXISTS decisions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    ts REAL NOT NULL,
    strategy TEXT NOT NULL,
    symbol TEXT NOT NULL,
    action TEXT NOT NULL,
    liquidity_check TEXT NOT NULL,
    regime TEXT,
    payload TEXT NOT NULL              -- full JSON decision record
);

CREATE TABLE IF NOT EXISTS trades (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    ts_open REAL NOT NULL,
    ts_close REAL,
    strategy TEXT NOT NULL,
    symbol TEXT NOT NULL,
    side TEXT NOT NULL,                -- LONG | SHORT
    quantity REAL NOT NULL,
    entry_price REAL NOT NULL,
    exit_price REAL,
    pnl REAL,
    status TEXT NOT NULL DEFAULT 'OPEN'  -- OPEN | CLOSED | LIQUIDATED
);

CREATE TABLE IF NOT EXISTS equity_curve (
    ts REAL PRIMARY KEY,
    equity REAL NOT NULL,
    realized_vol_annual REAL,
    daily_return REAL
);

CREATE TABLE IF NOT EXISTS kill_switch (
    id INTEGER PRIMARY KEY CHECK (id = 1),   -- singleton row
    engaged INTEGER NOT NULL DEFAULT 0,
    reason TEXT,
    engaged_ts REAL,
    requires_manual_reset INTEGER NOT NULL DEFAULT 0
);

CREATE TABLE IF NOT EXISTS strategy_status (
    strategy TEXT PRIMARY KEY,
    state TEXT NOT NULL,               -- ACTIVE | PAPER | RETIRED | HALTED
    backtest_sharpe REAL,
    paper_sharpe REAL,
    paper_start_ts REAL,
    updated_ts REAL
);

INSERT OR IGNORE INTO kill_switch (id, engaged) VALUES (1, 0);
"""


class Store:
    def __init__(self, db_path: Path | None = None):
        cfg = load_config()
        self.db_path = db_path or project_path(cfg["data"]["sqlite_path"])
        self.parquet_dir = project_path(cfg["data"]["parquet_dir"])
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.parquet_dir.mkdir(parents=True, exist_ok=True)
        with self._conn() as con:
            con.executescript(_SCHEMA)

    def _conn(self) -> sqlite3.Connection:
        con = sqlite3.connect(self.db_path, timeout=10)
        con.row_factory = sqlite3.Row
        return con

    # ------------------------------------------------------------------ #
    # Decisions
    # ------------------------------------------------------------------ #
    def insert_decision(self, d: "Decision") -> None:
        with self._conn() as con:
            con.execute(
                "INSERT INTO decisions (ts, strategy, symbol, action, "
                "liquidity_check, regime, payload) VALUES (?,?,?,?,?,?,?)",
                (d.ts, d.strategy, d.symbol, d.action, d.liquidity_check,
                 d.regime, d.to_json()),
            )

    def recent_decisions(self, n: int = 200) -> pd.DataFrame:
        with self._conn() as con:
            return pd.read_sql_query(
                "SELECT * FROM decisions ORDER BY ts DESC LIMIT ?",
                con, params=(n,),
            )

    # ------------------------------------------------------------------ #
    # Trades & equity
    # ------------------------------------------------------------------ #
    def open_trade(self, strategy: str, symbol: str, side: str,
                   quantity: float, entry_price: float) -> int:
        with self._conn() as con:
            cur = con.execute(
                "INSERT INTO trades (ts_open, strategy, symbol, side, "
                "quantity, entry_price) VALUES (?,?,?,?,?,?)",
                (time.time(), strategy, symbol, side, quantity, entry_price),
            )
            return int(cur.lastrowid)

    def close_trade(self, trade_id: int, exit_price: float,
                    status: str = "CLOSED") -> None:
        with self._conn() as con:
            row = con.execute(
                "SELECT side, quantity, entry_price FROM trades WHERE id=?",
                (trade_id,),
            ).fetchone()
            if row is None:
                raise KeyError(f"trade {trade_id} not found")
            sign = 1.0 if row["side"] == "LONG" else -1.0
            pnl = sign * (exit_price - row["entry_price"]) * row["quantity"]
            con.execute(
                "UPDATE trades SET ts_close=?, exit_price=?, pnl=?, status=? "
                "WHERE id=?",
                (time.time(), exit_price, pnl, status, trade_id),
            )

    def open_trades(self) -> pd.DataFrame:
        with self._conn() as con:
            return pd.read_sql_query(
                "SELECT * FROM trades WHERE status='OPEN'", con)

    def closed_trades(self, strategy: str | None = None) -> pd.DataFrame:
        q = "SELECT * FROM trades WHERE status != 'OPEN'"
        params: tuple[Any, ...] = ()
        if strategy:
            q += " AND strategy=?"
            params = (strategy,)
        with self._conn() as con:
            return pd.read_sql_query(q + " ORDER BY ts_close", con, params=params)

    def append_equity(self, equity: float, realized_vol: float | None = None,
                      daily_return: float | None = None) -> None:
        with self._conn() as con:
            con.execute(
                "INSERT OR REPLACE INTO equity_curve VALUES (?,?,?,?)",
                (time.time(), equity, realized_vol, daily_return),
            )

    def equity_curve(self) -> pd.DataFrame:
        with self._conn() as con:
            return pd.read_sql_query(
                "SELECT * FROM equity_curve ORDER BY ts", con)

    # ------------------------------------------------------------------ #
    # Kill switch (persistent manual-override state)
    # ------------------------------------------------------------------ #
    def engage_kill_switch(self, reason: str,
                           requires_manual_reset: bool = True) -> None:
        with self._conn() as con:
            con.execute(
                "UPDATE kill_switch SET engaged=1, reason=?, engaged_ts=?, "
                "requires_manual_reset=? WHERE id=1",
                (reason, time.time(), int(requires_manual_reset)),
            )

    def reset_kill_switch(self) -> None:
        """Manual reset — only ever called by a human via dashboard/CLI."""
        with self._conn() as con:
            con.execute(
                "UPDATE kill_switch SET engaged=0, reason=NULL, "
                "engaged_ts=NULL, requires_manual_reset=0 WHERE id=1")

    def kill_switch_state(self) -> dict[str, Any]:
        with self._conn() as con:
            row = con.execute("SELECT * FROM kill_switch WHERE id=1").fetchone()
            return dict(row)

    # ------------------------------------------------------------------ #
    # Strategy status
    # ------------------------------------------------------------------ #
    def upsert_strategy_status(self, strategy: str, state: str,
                               backtest_sharpe: float | None = None,
                               paper_sharpe: float | None = None,
                               paper_start_ts: float | None = None) -> None:
        with self._conn() as con:
            con.execute(
                "INSERT INTO strategy_status VALUES (?,?,?,?,?,?) "
                "ON CONFLICT(strategy) DO UPDATE SET state=excluded.state, "
                "backtest_sharpe=COALESCE(excluded.backtest_sharpe, backtest_sharpe), "
                "paper_sharpe=COALESCE(excluded.paper_sharpe, paper_sharpe), "
                "paper_start_ts=COALESCE(excluded.paper_start_ts, paper_start_ts), "
                "updated_ts=excluded.updated_ts",
                (strategy, state, backtest_sharpe, paper_sharpe,
                 paper_start_ts, time.time()),
            )

    def strategy_status(self, strategy: str) -> dict[str, Any] | None:
        with self._conn() as con:
            row = con.execute(
                "SELECT * FROM strategy_status WHERE strategy=?",
                (strategy,)).fetchone()
            return dict(row) if row else None

    # ------------------------------------------------------------------ #
    # Parquet helpers
    # ------------------------------------------------------------------ #
    def write_bars(self, symbol: str, df: pd.DataFrame) -> Path:
        path = self.parquet_dir / f"bars_{symbol}.parquet"
        df.to_parquet(path)
        return path

    def read_bars(self, symbol: str) -> pd.DataFrame:
        return pd.read_parquet(self.parquet_dir / f"bars_{symbol}.parquet")

    def write_universe_snapshot(self, df: pd.DataFrame, as_of: str) -> Path:
        path = self.parquet_dir / f"universe_{as_of}.parquet"
        df.to_parquet(path)
        return path
