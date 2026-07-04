"""Phase 1-C self-test: mock environment verification.

Simulates websocket quote streams and order-rejection scenarios and asserts
that the liquidity guard, transaction-cost filter, sizing caps, kill
switches, universe filters, and backtest protocol guards all fire correctly.

Run:  pytest tests/ -q      or      python -m pytest tests/
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import pandas as pd
import pytest

from core.config import enabled_strategies, load_config, risk_params
from data.store import Store
from execution.broker import MockBroker
from research.backtest import BacktestEngine
from research.costs import CostModel
from research.universe import build_universe
from risk import kill_switch
from risk.engine import OrderRequest, Quote, RiskEngine


# ---------------------------------------------------------------------- #
# Config discipline
# ---------------------------------------------------------------------- #
def test_exactly_one_strategy_enabled():
    assert enabled_strategies() == ["pairs_trading"]


def test_risk_params_are_immutable():
    rp = risk_params()
    with pytest.raises(TypeError):
        rp["liquidity_guard"]["max_spread_bps"] = 999.0  # type: ignore
    with pytest.raises(TypeError):
        rp["new_key"] = {}  # type: ignore


# ---------------------------------------------------------------------- #
# Universe builder
# ---------------------------------------------------------------------- #
def test_universe_filters():
    snap = pd.DataFrame([
        # symbol      price  adv       spread  sector    borrowable
        ("GOOD",      50.0,  100e6,    0.03,   "Tech",   True),
        ("PENNY",      3.0,  100e6,    0.03,   "Tech",   True),   # < $5
        ("ILLIQ",     50.0,   5e6,     0.03,   "Tech",   True),   # ADV < $20M
        ("WIDE",      50.0,  100e6,    0.30,   "Tech",   True),   # spread > .15%
        ("HTB",       50.0,  100e6,    0.03,   "Tech",   False),  # hard to borrow
    ], columns=["symbol", "price", "adv_usd", "avg_spread_pct", "sector",
                "borrowable"])
    out = build_universe(snap)
    eligible = set(out.loc[out["eligible"], "symbol"])
    assert eligible == {"GOOD"}


# ---------------------------------------------------------------------- #
# Cost model realism
# ---------------------------------------------------------------------- #
def test_slippage_scales_with_adv_participation():
    cm = CostModel.from_config()
    small = cm.slippage_bps(trade_notional=10_000, adv_usd=100e6)
    big = cm.slippage_bps(trade_notional=5e6, adv_usd=100e6)  # 5% of ADV
    assert small == pytest.approx(3.0, abs=0.1)   # ~base only
    assert big == pytest.approx(3.0 + 5.0 * 5.0, abs=0.2)


def test_borrow_cost_band():
    cm = CostModel.from_config()
    cheap = cm.borrow_cost(1_000_000, holding_days=252, hard_to_borrow_score=0)
    rich = cm.borrow_cost(1_000_000, holding_days=252, hard_to_borrow_score=1)
    assert cheap == pytest.approx(20_000, rel=0.01)   # 2% annual
    assert rich == pytest.approx(40_000, rel=0.01)    # 4% annual


def test_latency_penalty_positive():
    cm = CostModel.from_config()
    assert cm.latency_penalty_bps(daily_vol_pct=2.0) > 0


# ---------------------------------------------------------------------- #
# Risk engine gauntlet — the core Phase 1-C scenarios
# ---------------------------------------------------------------------- #
@pytest.fixture()
def engine(tmp_path):
    store = Store(db_path=tmp_path / "test.db")
    return RiskEngine(store=store)


def _order(edge_bps=60.0, side="LONG"):
    return OrderRequest(
        strategy="pairs_trading", symbol="GOOD", side=side,
        signal="test signal z=2.3", expected_edge_bps=edge_bps,
        win_prob=0.58, win_loss_ratio=1.4, regime="low_vol_rangebound")


def test_liquidity_guard_vetoes_wide_spread(engine):
    q = Quote("GOOD", bid=99.90, ask=100.10, adv_usd=100e6)  # 20bps spread
    v = engine.evaluate_order(_order(), q, 1_000_000, 0.08)
    assert not v.approved and "spread" in v.reason


def test_liquidity_guard_vetoes_low_adv(engine):
    q = Quote("GOOD", bid=99.999, ask=100.001, adv_usd=5e6)
    v = engine.evaluate_order(_order(), q, 1_000_000, 0.08)
    assert not v.approved and "ADV" in v.reason


def test_cost_filter_vetoes_thin_edge(engine):
    q = Quote("GOOD", bid=99.999, ask=100.001, adv_usd=100e6)
    # ~15bps edge vs ~3x friction requirement -> must veto
    v = engine.evaluate_order(_order(edge_bps=15.0), q, 1_000_000, 0.08)
    assert not v.approved and v.reason.startswith("cost_filter")


def test_good_order_approved_and_heat_capped(engine):
    q = Quote("GOOD", bid=99.999, ask=100.001, adv_usd=500e6,
              daily_vol_pct=1.0)
    v = engine.evaluate_order(_order(edge_bps=80.0), q, 1_000_000, 0.08)
    assert v.approved
    assert v.heat <= risk_params()["sizing"]["max_heat_per_position"] + 1e-12


def test_vol_ceiling_scales_down(engine):
    q = Quote("GOOD", bid=99.999, ask=100.001, adv_usd=500e6,
              daily_vol_pct=1.0)
    calm = engine.evaluate_order(_order(edge_bps=80.0), q, 1_000_000, 0.08)
    hot = engine.evaluate_order(_order(edge_bps=80.0), q, 1_000_000, 0.13)
    assert hot.heat < calm.heat * 0.75  # vol-target shrink + 20% breach cut


def test_daily_drawdown_kill_switch_blocks_orders(engine):
    triggered = engine.check_kill_switches(
        daily_pnl_pct=-0.07, recent_trade_pnls=[], beta_drift=0.0)
    assert "LIQUIDATE_ALL" in triggered
    q = Quote("GOOD", bid=99.999, ask=100.001, adv_usd=500e6)
    v = engine.evaluate_order(_order(edge_bps=200.0), q, 1_000_000, 0.08)
    assert not v.approved and v.reason.startswith("kill_switch_engaged")


def test_consecutive_losers_halves_size(engine):
    q = Quote("GOOD", bid=99.999, ask=100.001, adv_usd=500e6,
              daily_vol_pct=1.0)
    before = engine.evaluate_order(_order(edge_bps=100.0), q, 1_000_000, 0.08)
    triggered = engine.check_kill_switches(
        daily_pnl_pct=-0.01, recent_trade_pnls=[-1, -2, -1, -3],
        beta_drift=0.0)
    assert "REDUCE_SIZE_50PCT_48H" in triggered
    after = engine.evaluate_order(_order(edge_bps=100.0), q, 1_000_000, 0.08)
    assert after.heat == pytest.approx(before.heat * 0.5, rel=1e-6)


def test_beta_drift_halts(engine):
    triggered = engine.check_kill_switches(
        daily_pnl_pct=0.0, recent_trade_pnls=[], beta_drift=0.35)
    assert "HALT_BETA_DRIFT" in triggered


# ---------------------------------------------------------------------- #
# Mock websocket stream + order rejection scenarios
# ---------------------------------------------------------------------- #
def test_websocket_stream_and_rejections(engine, tmp_path):
    broker = MockBroker(reject_symbols={"REJECTME"}, latency_ms=1.0)
    specs = [
        {"symbol": "GOOD", "price": 100.0, "spread_bps": 2.0,
         "adv_usd": 500e6, "daily_vol_pct": 1.0},
        {"symbol": "WIDE", "price": 50.0, "spread_bps": 40.0,
         "adv_usd": 500e6, "daily_vol_pct": 1.0},
        {"symbol": "REJECTME", "price": 20.0, "spread_bps": 2.0,
         "adv_usd": 500e6, "daily_vol_pct": 1.0},
    ]
    approved, vetoed, rejected = 0, 0, 0
    for quote in broker.stream_quotes(specs, n_ticks=30):
        order_req = OrderRequest(
            strategy="pairs_trading", symbol=quote.symbol, side="LONG",
            signal="stream test", expected_edge_bps=90.0, win_prob=0.58,
            win_loss_ratio=1.4, regime="low_vol_rangebound")
        v = engine.evaluate_order(order_req, quote, 1_000_000, 0.08)
        if not v.approved:
            vetoed += 1
            continue
        order = broker.submit_market_order(quote.symbol, v.quantity, "buy")
        if order.status == "rejected":
            rejected += 1
        else:
            approved += 1
    assert vetoed > 0, "wide-spread quotes must be vetoed by liquidity guard"
    assert rejected > 0, "broker rejection path must be exercised"
    assert approved > 0, "clean quotes must trade"


# ---------------------------------------------------------------------- #
# Kill switch persistence (manual override survives across instances)
# ---------------------------------------------------------------------- #
def test_master_kill_switch_liquidates_and_persists(tmp_path, monkeypatch):
    db = tmp_path / "ks.db"
    store = Store(db_path=db)
    monkeypatch.setattr("risk.kill_switch.Store", lambda: Store(db_path=db))
    store.open_trade("pairs_trading", "GOOD", "LONG", 100, 50.0)

    result = kill_switch.engage("test kill", broker=None)
    assert result["engaged"] and "GOOD" in result["liquidated"]
    assert Store(db_path=db).kill_switch_state()["engaged"] == 1
    assert Store(db_path=db).open_trades().empty

    # survives a fresh Store instance (i.e., a process restart)
    assert Store(db_path=db).kill_switch_state()["requires_manual_reset"] == 1
    kill_switch.manual_reset("pytest")
    assert Store(db_path=db).kill_switch_state()["engaged"] == 0


# ---------------------------------------------------------------------- #
# Backtest protocol guards
# ---------------------------------------------------------------------- #
def _tiny_dataset(years: float, with_delisted: bool) -> pd.DataFrame:
    dates = pd.bdate_range(end="2026-06-30", periods=int(252 * years))
    rng = np.random.default_rng(0)
    rows = []
    for sym in ("AAA", "BBB"):
        price = 100 * np.exp(np.cumsum(rng.normal(0, 0.01, len(dates))))
        rows.append(pd.DataFrame({
            "date": dates, "symbol": sym, "close": price,
            "volume": 1e6, "adv_usd": 50e6, "sector": "Tech",
            "delisted": with_delisted and sym == "BBB",
        }))
    return pd.concat(rows, ignore_index=True)


def test_backtest_refuses_short_history():
    with pytest.raises(ValueError, match="10"):
        BacktestEngine(_tiny_dataset(years=4, with_delisted=True))


def test_backtest_refuses_survivorship_biased_data():
    with pytest.raises(ValueError, match="delisted"):
        BacktestEngine(_tiny_dataset(years=11, with_delisted=False))
