"""Broker adapters.

`AlpacaPaperBroker` talks to Alpaca's paper API using credentials from .env.
It intentionally refuses to start if the placeholders are still in place.

`MockBroker` simulates websocket quotes and order handling — including
rejection scenarios — for the Phase 1-C self-test. No network needed.
"""

from __future__ import annotations

import os
import random
import time
from dataclasses import dataclass, field

from dotenv import load_dotenv

from core.journal import Journal
from risk.engine import Quote

PLACEHOLDERS = {"", "YOUR_ALPACA_API_KEY_HERE", "YOUR_ALPACA_SECRET_KEY_HERE"}


class CredentialsMissing(RuntimeError):
    pass


class AlpacaPaperBroker:
    """Thin REST adapter for Alpaca paper trading (stdlib HTTP, no SDK)."""

    def __init__(self):
        load_dotenv()
        self.key = os.getenv("ALPACA_API_KEY", "")
        self.secret = os.getenv("ALPACA_SECRET_KEY", "")
        self.base_url = os.getenv("BASE_URL", "https://paper-api.alpaca.markets")
        if self.key in PLACEHOLDERS or self.secret in PLACEHOLDERS:
            raise CredentialsMissing(
                "\n" + "=" * 72 + "\n"
                "  BROKER CREDENTIALS MISSING\n"
                "  Paste your Alpaca paper keys into the .env file at the\n"
                "  project root (ALPACA_API_KEY / ALPACA_SECRET_KEY) before\n"
                "  starting paper trading. The .env file is gitignored.\n"
                + "=" * 72)

    def _request(self, method: str, path: str, body: dict | None = None) -> dict:
        import json as _json
        import urllib.request
        req = urllib.request.Request(
            self.base_url + path,
            data=_json.dumps(body).encode() if body else None,
            method=method,
            headers={
                "APCA-API-KEY-ID": self.key,
                "APCA-API-SECRET-KEY": self.secret,
                "Content-Type": "application/json",
            })
        with urllib.request.urlopen(req, timeout=15) as resp:
            return _json.loads(resp.read())

    def account(self) -> dict:
        return self._request("GET", "/v2/account")

    def submit_market_order(self, symbol: str, qty: float, side: str) -> dict:
        return self._request("POST", "/v2/orders", {
            "symbol": symbol, "qty": str(abs(qty)),
            "side": "buy" if side in ("LONG", "buy") else "sell",
            "type": "market", "time_in_force": "day",
        })

    def liquidate(self, symbol: str, side: str, qty: float) -> float | None:
        order = self.submit_market_order(
            symbol, qty, "sell" if side == "LONG" else "buy")
        price = order.get("filled_avg_price")
        return float(price) if price else None

    def is_borrowable(self, symbol: str) -> bool:
        try:
            asset = self._request("GET", f"/v2/assets/{symbol}")
            return bool(asset.get("shortable")) and bool(asset.get("easy_to_borrow"))
        except Exception:
            return False  # unknown == not borrowable; we never guess


# ====================================================================== #
# Mock environment for the Phase 1-C self-test
# ====================================================================== #
@dataclass
class MockOrder:
    symbol: str
    qty: float
    side: str
    status: str = "accepted"
    fill_price: float | None = None
    fill_ts: float | None = None


class MockBroker:
    """Simulated broker: streaming quotes, latency, and order rejections."""

    def __init__(self, seed: int = 7, reject_symbols: set[str] | None = None,
                 latency_ms: float = 150.0):
        self.rng = random.Random(seed)
        self.reject_symbols = reject_symbols or set()
        self.latency_ms = latency_ms
        self.orders: list[MockOrder] = []
        self.journal = Journal()
        self._prices: dict[str, float] = {}

    # ---- simulated websocket quote stream --------------------------- #
    def stream_quotes(self, symbols_specs: list[dict], n_ticks: int = 50):
        """Yield Quote objects tick by tick, like a websocket feed.

        Each spec: {symbol, price, spread_bps, adv_usd, daily_vol_pct}
        """
        for spec in symbols_specs:
            self._prices[spec["symbol"]] = spec["price"]
        for _ in range(n_ticks):
            spec = self.rng.choice(symbols_specs)
            sym = spec["symbol"]
            self._prices[sym] *= 1.0 + self.rng.gauss(0, 0.0005)
            mid = self._prices[sym]
            half_spread = mid * spec["spread_bps"] / 10_000.0 / 2.0
            yield Quote(
                symbol=sym,
                bid=mid - half_spread,
                ask=mid + half_spread,
                adv_usd=spec["adv_usd"],
                daily_vol_pct=spec.get("daily_vol_pct", 2.0),
            )

    # ---- order handling with rejection scenarios --------------------- #
    def submit_market_order(self, symbol: str, qty: float, side: str) -> MockOrder:
        order = MockOrder(symbol=symbol, qty=qty, side=side)
        if symbol in self.reject_symbols:
            order.status = "rejected"
            self.journal.system_event("WARNING", "order_rejected",
                                      symbol=symbol, side=side, qty=qty,
                                      reason="mock broker rejection scenario")
        else:
            time.sleep(self.latency_ms / 1000.0)  # simulate 150ms fill delay
            order.status = "filled"
            order.fill_price = self._prices.get(symbol, 100.0)
            order.fill_ts = time.time()
        self.orders.append(order)
        return order

    def liquidate(self, symbol: str, side: str, qty: float) -> float | None:
        order = self.submit_market_order(
            symbol, qty, "sell" if side == "LONG" else "buy")
        return order.fill_price

    def is_borrowable(self, symbol: str) -> bool:
        return symbol not in self.reject_symbols
