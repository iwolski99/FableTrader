"""FableTrader Monitor — Streamlit dashboard.

Run:  streamlit run dashboard/app.py

Panels:
    1. System Health & Logs — live human-readable stream of JSON events.
    2. Core Strategy Tracker — Sharpe / max drawdown for the ONE enabled
       strategy.
    3. Master Kill Switch — liquidates all open positions and locks the
       system in a persistent manual-override state.
"""

from __future__ import annotations

import os
import sys
import time
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd
import streamlit as st

from core.config import enabled_strategies, load_config
from core.journal import Journal
from data.store import Store
from research.backtest import annualized_sharpe, max_drawdown
from risk import kill_switch

st.set_page_config(page_title="FableTrader Monitor", page_icon="📉",
                   layout="wide")

cfg = load_config()
store = Store()
journal = Journal()
active_strategy = enabled_strategies(cfg)[0]

# ---------------------------------------------------------------------- #
# Header + kill-switch state banner
# ---------------------------------------------------------------------- #
ks = store.kill_switch_state()

left, right = st.columns([3, 1])
with left:
    st.title("FableTrader Monitor")
    st.caption(
        f"Active strategy: **{active_strategy}** · all others disabled by "
        f"config · risk parameters frozen at startup")
with right:
    if ks["engaged"]:
        st.error("KILL SWITCH ENGAGED")
    else:
        st.success("SYSTEM ARMED")

if ks["engaged"]:
    st.error(
        f"**Manual override active.** Reason: {ks['reason']} — engaged at "
        f"{datetime.fromtimestamp(ks['engaged_ts']).strftime('%Y-%m-%d %H:%M:%S') if ks['engaged_ts'] else 'n/a'}. "
        f"All order flow is rejected until a human resets below.")

st.divider()

# ---------------------------------------------------------------------- #
# 3. MASTER KILL SWITCH
# ---------------------------------------------------------------------- #
st.subheader("Master Kill Switch")
kcol1, kcol2 = st.columns([1, 2])
with kcol1:
    if not ks["engaged"]:
        if st.button("🛑 KILL — LIQUIDATE ALL POSITIONS", type="primary",
                     width="stretch"):
            result = kill_switch.engage("manual kill switch (dashboard)")
            st.warning(
                f"Kill switch engaged. Liquidated: "
                f"{', '.join(result['liquidated']) or 'no open positions'}")
            st.rerun()
    else:
        st.checkbox("I confirm the incident is understood and resolved",
                    key="reset_confirm")
        if st.button("Reset manual override", disabled=not
                     st.session_state.get("reset_confirm", False),
                     width="stretch"):
            kill_switch.manual_reset()
            st.rerun()
with kcol2:
    st.caption(
        "Engaging immediately liquidates every open position via the broker "
        "and writes a persistent lock to SQLite. The lock survives restarts; "
        "the bot rejects all new orders until a human resets it here.")

st.divider()

# ---------------------------------------------------------------------- #
# 2. CORE STRATEGY TRACKER
# ---------------------------------------------------------------------- #
st.subheader(f"Strategy Tracker — {active_strategy}")

equity = store.equity_curve()
trades = store.closed_trades(active_strategy)
status = store.strategy_status(active_strategy)

m1, m2, m3, m4 = st.columns(4)
if not equity.empty and equity["daily_return"].notna().sum() >= 5:
    rets = equity.set_index("ts")["daily_return"].dropna()
    m1.metric("Sharpe (live/paper)", f"{annualized_sharpe(rets):.2f}")
    m2.metric("Max Drawdown", f"{max_drawdown(rets):.1%}")
else:
    m1.metric("Sharpe (live/paper)", "—")
    m2.metric("Max Drawdown", "—")
m3.metric("Backtest Sharpe",
          f"{status['backtest_sharpe']:.2f}"
          if status and status.get("backtest_sharpe") else "—")
m4.metric("Closed trades", len(trades))

if not equity.empty:
    curve = equity.copy()
    curve["time"] = pd.to_datetime(curve["ts"], unit="s")
    st.line_chart(curve.set_index("time")["equity"], height=220)
else:
    st.info("No equity history yet — run the self-test or start paper trading.")

open_pos = store.open_trades()
if not open_pos.empty:
    st.caption("Open positions")
    st.dataframe(open_pos[["symbol", "side", "quantity", "entry_price"]],
                 width="stretch", hide_index=True)

st.divider()

# ---------------------------------------------------------------------- #
# 1. SYSTEM HEALTH & LOGS
# ---------------------------------------------------------------------- #
st.subheader("System Health & Logs")

tab_dec, tab_sys = st.tabs(["Trade decisions", "System events"])

def _fmt_ts(ts: float) -> str:
    return datetime.fromtimestamp(ts).strftime("%H:%M:%S")

with tab_dec:
    decisions = journal.tail_decisions(cfg["dashboard"]["log_tail_lines"])
    if decisions:
        rows = []
        for d in reversed(decisions):
            rows.append({
                "time": _fmt_ts(d.get("ts", 0)),
                "action": d.get("action"),
                "symbol": d.get("symbol"),
                "signal": d.get("signal"),
                "edge (bps)": d.get("expected_edge_bps"),
                "friction (bps)": round(d.get("expected_friction_bps") or 0, 1),
                "risk contrib %": round(d.get("risk_contribution_pct") or 0, 2),
                "liquidity": d.get("liquidity_check"),
                "regime": d.get("regime"),
                "veto": d.get("vetoed_by") or "",
            })
        st.dataframe(pd.DataFrame(rows), width="stretch",
                     hide_index=True, height=320)
    else:
        st.info("No trade decisions journaled yet.")

with tab_sys:
    events = journal.tail_system(cfg["dashboard"]["log_tail_lines"])
    if events:
        for e in reversed(events[-50:]):
            level = e.get("level", "INFO")
            line = (f"`{_fmt_ts(e.get('ts', 0))}` **{level}** — "
                    f"{e.get('event')} · "
                    + ", ".join(f"{k}={v}" for k, v in e.items()
                                if k not in ("ts", "ts_iso", "level", "event")))
            if level == "CRITICAL":
                st.error(line)
            elif level == "WARNING":
                st.warning(line)
            else:
                st.write(line)
    else:
        st.info("No system events yet.")

st.caption(f"Auto-refreshes every 10s · {datetime.now():%Y-%m-%d %H:%M:%S} · "
           f"config: risk section read-only after startup")

# Lightweight auto-refresh without extra dependencies. Disabled under test
# harnesses (AppTest) so smoke tests terminate.
if os.environ.get("FABLETRADER_TEST") != "1":
    time.sleep(10)
    st.rerun()
