"""Master Kill Switch — wired to the dashboard's red button.

Engaging it:
    1. liquidates every open position at market (via the broker adapter),
    2. persists an engaged + manual-override state in SQLite that survives
       restarts — the bot will refuse all new orders until a human calls
       `manual_reset()` (dashboard confirm or CLI).
"""

from __future__ import annotations

from core.journal import Journal
from data.store import Store


def engage(reason: str = "manual kill switch (dashboard)",
           broker=None) -> dict:
    """Liquidate everything and lock the system. Returns a summary."""
    store = Store()
    journal = Journal()

    open_positions = store.open_trades()
    liquidated = []
    for _, t in open_positions.iterrows():
        exit_price = None
        if broker is not None:
            exit_price = broker.liquidate(t["symbol"], t["side"], t["quantity"])
        # Without a live broker (paper offline), close at entry as placeholder
        # so the book is flat; real fills reconcile when the broker returns.
        store.close_trade(int(t["id"]),
                          exit_price if exit_price else float(t["entry_price"]),
                          status="LIQUIDATED")
        liquidated.append(t["symbol"])

    store.engage_kill_switch(reason, requires_manual_reset=True)
    journal.system_event("CRITICAL", "master_kill_switch_engaged",
                         reason=reason, liquidated=liquidated)
    return {"engaged": True, "reason": reason, "liquidated": liquidated}


def manual_reset(operator: str = "dashboard") -> dict:
    """Human-only reset. Clears the engaged state."""
    store = Store()
    Journal().system_event("WARNING", "kill_switch_manual_reset",
                           operator=operator)
    store.reset_kill_switch()
    return {"engaged": False}


def status() -> dict:
    return Store().kill_switch_state()
