"""A small synthetic market, a halal screen, and a desk on a fake Alpaca."""

from __future__ import annotations

import uuid
from datetime import date, timedelta
from typing import Any

import numpy as np
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncEngine

from halal_trader.agent.desk import BuyOrder, Desk
from halal_trader.agent.panel import Panel
from halal_trader.config import AgentSettings
from halal_trader.domain.models import Account, Position
from halal_trader.market_hours import today_eastern
from halal_trader.trading.protective_stops import ProtectedBroker
from tests._core_fakes import screen

NAMES = ("AAA", "BBB", "CCC", "DDD")


class FakeAlpaca:
    """An Alpaca paper account that fills at ``prices`` and rests stop orders."""

    def __init__(self, cash: float = 100_000.0, **prices: float) -> None:
        self.cash = cash
        self.prices = prices or dict.fromkeys(NAMES, 100.0)
        self.held: dict[str, float] = {}
        self.cost: dict[str, float] = {}
        self.orders: dict[str, dict[str, Any]] = {}
        self.refuse: str | None = None  # answer orders with this error
        self.lose_reply = False  # place the order, then fail the call
        self.fill_share = 1.0

    async def get_account_info(self) -> Account:
        equity = self.cash + sum(q * self.prices[s] for s, q in self.held.items())
        return Account(
            equity=equity, cash=self.cash, buying_power=self.cash, portfolio_value=equity
        )

    async def get_all_positions(self) -> list[Position]:
        return [
            Position(symbol=s, qty=q, avg_entry_price=self.cost[s], current_price=self.prices[s])
            for s, q in self.held.items()
            if q > 1e-9
        ]

    async def get_stock_snapshot(self, symbols: str) -> dict[str, Any]:
        return {
            s: {"latestTrade": {"p": self.prices[s]}}
            for s in symbols.split(",")
            if s in self.prices
        }

    def _fill(self, order: dict[str, Any], quantity: float, price: float) -> None:
        symbol, sign = order["symbol"], 1 if order["side"] == "buy" else -1
        self.held[symbol] = self.held.get(symbol, 0.0) + sign * quantity
        assert self.held[symbol] > -1e-9, "sold short"
        self.cash -= sign * quantity * price
        self.cost[symbol] = price if sign > 0 else self.cost[symbol]
        order.update(filled_qty=str(quantity), filled_avg_price=str(price))

    def _new(self, **order: Any) -> dict[str, Any]:
        order |= {"id": f"o{len(self.orders) + 1}", "status": "new"}
        self.orders[order["id"]] = order
        return order

    def resting(self) -> list[dict[str, Any]]:
        return [o for o in self.orders.values() if o["status"] == "new"]

    async def place_order(
        self,
        symbol: str,
        side: str,
        quantity: float,
        order_type: str = "market",
        time_in_force: str = "day",
        *,
        client_order_id: str | None = None,
    ) -> Any:
        if self.refuse:
            return {"error": {"status": 403, "detail": self.refuse}}
        order = self._new(
            symbol=symbol, side=side, qty=str(quantity), client_order_id=client_order_id
        )
        filled = quantity * self.fill_share
        self._fill(order, filled, self.prices[symbol])
        order["status"] = "filled" if self.fill_share == 1 else "partially_filled"
        if self.lose_reply:
            raise TimeoutError("no answer")
        return dict(order)

    async def place_stop_order(
        self, symbol: str, quantity: float, stop_price: float, *, client_order_id: str
    ) -> Any:
        return self._new(
            symbol=symbol,
            side="sell",
            qty=str(quantity),
            stop_price=str(stop_price),
            client_order_id=client_order_id,
        )

    def hit_stop(self, symbol: str, price: float) -> None:
        [order] = [o for o in self.resting() if o["symbol"] == symbol]
        self._fill(order, float(order["qty"]), price)
        order["status"] = "filled"

    async def list_orders(self, *, status: str, symbols: Any = ()) -> list[dict[str, Any]]:
        return [
            dict(o)
            for o in self.orders.values()
            if (o["status"] == "new") == (status == "open")
            and (not symbols or o["symbol"] in symbols)
        ]

    async def get_order_by_id(self, order_id: str) -> dict[str, Any]:
        return dict(self.orders[order_id])

    async def get_order_by_client_id(self, client_order_id: str) -> dict[str, Any] | None:
        return next(
            (dict(o) for o in self.orders.values() if o["client_order_id"] == client_order_id), None
        )

    async def cancel_order(self, symbol: str, order_id: str) -> dict[str, Any]:
        if self.orders[order_id]["status"] in ("new", "partially_filled"):
            self.orders[order_id]["status"] = "canceled"
        return {}


async def market(
    engine: AsyncEngine, verdicts: dict[str, str] | None = None, *, as_of: date | None = None
) -> None:
    """Today's halal screen, and enough traded dollars for every name."""
    today = today_eastern()
    names = verdicts or dict.fromkeys(NAMES, "halal")
    await screen(engine, as_of or today, {s: (v, 100.0, 1e7) for s, v in names.items()})
    async with engine.begin() as conn:
        await conn.execute(
            text(
                "INSERT INTO daily_bars (symbol, day, adjustment, open, high, low, close, volume, "
                "fetched_at) VALUES (:s, :d, 'raw', 100, 101, 99, 100, 1000000, now()) "
                "ON CONFLICT DO NOTHING"
            ),
            [{"s": s, "d": today - timedelta(days=k)} for s in names for k in range(1, 21)],
        )


def desk(engine: AsyncEngine, alpaca: FakeAlpaca, **limits: Any) -> Desk:
    return Desk(
        engine,
        "agent",
        ProtectedBroker(alpaca),  # type: ignore[arg-type]
        AgentSettings(**limits),
        is_open=lambda: True,
        fill_timeout=0.05,
    )


def order(symbol: str = "AAA", **changes: Any) -> BuyOrder:
    values: dict[str, Any] = {
        "symbol": symbol,
        "weight_pct": 10.0,
        "stop_price": 92.0,
        "target_price": None,
        "review_in_days": 10,
        "thesis": "it should rise",
        "invalidation": "it falls",
    }
    return BuyOrder(**(values | changes))


async def orders(engine: AsyncEngine) -> list[Any]:
    async with engine.connect() as conn:
        return list((await conn.execute(text("SELECT * FROM agent_orders ORDER BY id"))).all())


async def new_session(engine: AsyncEngine, book: str = "agent", **values: Any) -> int:
    row = {
        "book": book,
        "kind": "scheduled",
        "trigger": "10:20",
        "day": today_eastern(),
        "status": "done",
        "summary": None,
    } | values
    async with engine.begin() as conn:
        return int(
            (
                await conn.execute(
                    text(
                        "INSERT INTO agent_sessions (book, kind, trigger, day, started_at, status, "
                        "model, prompt_version, turns, input_tokens, output_tokens, "
                        "cache_read_tokens, cache_write_tokens, cost_usd, summary) VALUES (:book, "
                        ":kind, :trigger, :day, now(), :status, 'm', 'p', 1, 0, 0, 0, 0, 0, "
                        ":summary) RETURNING id"
                    ),
                    row,
                )
            ).scalar_one()
        )


def panel(days: int = 900, names: int = 40, *, seed: int = 7) -> Panel:
    """Random walks with no edge in them, SPY and SPUS at the end."""
    rng = np.random.default_rng(seed)
    symbols = [f"S{i:02d}" for i in range(names)] + ["SPY", "SPUS"]
    steps = rng.normal(0.0003, 0.02, (len(symbols), days))
    close = (50 * np.exp(np.cumsum(steps, axis=1))).astype(np.float32)
    opened = (close * np.exp(rng.normal(0, 0.003, close.shape))).astype(np.float32)
    day, calendar = date(2020, 6, 1), []
    while len(calendar) < days:
        if day.weekday() < 5:
            calendar.append(day)
        day += timedelta(days=1)
    halal = np.ones(close.shape, dtype=np.bool_)
    halal[-2:] = False
    results = np.zeros(close.shape, dtype=np.bool_)
    results[:, ::63] = True
    return Panel(
        days=calendar,
        symbols=symbols,
        open=opened,
        high=np.maximum(opened, close) * np.float32(1.005),
        low=np.minimum(opened, close) * np.float32(0.995),
        close=close,
        volume=np.full(close.shape, 2e6, dtype=np.float32),
        halal=halal,
        results=results,
        sectors=["Technology"] * len(symbols),
    )


def client_id() -> str:
    return f"agent-{uuid.uuid4().hex}"
