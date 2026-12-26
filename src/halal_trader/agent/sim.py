"""The twin's broker: real prices, no account.

Its truth is the agent's own tables. Cash is the starting equity plus every
recorded sale minus every recorded buy; positions are the open rows. So the
twin runs on desk.py unchanged, and a restart loses nothing.

Two things differ from the first agent's Alpaca paper account, and score.py
measures both. No dividend is credited here, while Alpaca credits some of them,
late. And an order fills at once at the quote, which has cost less than Alpaca's
paper fills. Both favour neither side of the four copied pairs, whose two books
are simulated.
"""

from __future__ import annotations

import uuid
from collections.abc import Awaitable, Callable, Sequence
from typing import Any

from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncEngine

from halal_trader.domain.models import Account, Position
from halal_trader.trading.bars import parse_snapshot
from halal_trader.trading.protective_stops import FilledStop, SyncResult, stop_for

SLIPPAGE = 0.0005  # when the quote is missing or too wide to believe
BELIEVABLE_SPREAD = 0.003

Snapshots = Callable[[str], Awaitable[Any]]


class SimBroker:
    def __init__(
        self, engine: AsyncEngine, book: str, snapshots: Snapshots, *, start_equity: float
    ) -> None:
        self._engine = engine
        self._book = book
        self._snapshots = snapshots
        self._start = start_equity
        self._orders: dict[str, dict[str, Any]] = {}

    async def get_stock_snapshot(self, symbols: str) -> Any:
        return await self._snapshots(symbols)

    async def _prices(self, symbols: Sequence[str]) -> dict[str, Any]:
        if not symbols:
            return {}
        payload = await self._snapshots(",".join(symbols))
        return {s: snap for s in symbols if (snap := parse_snapshot(payload or {}, s)) is not None}

    async def get_all_positions(self) -> list[Position]:
        async with self._engine.connect() as conn:
            rows = (
                await conn.execute(
                    text(
                        "SELECT symbol, quantity, entry_price FROM agent_positions "
                        "WHERE book = :b AND closed_at IS NULL ORDER BY symbol"
                    ),
                    {"b": self._book},
                )
            ).all()
        snaps = await self._prices([r.symbol for r in rows])
        out = []
        for r in rows:
            snap = snaps.get(r.symbol)
            price = (snap and (snap.last_trade or snap.daily_close)) or r.entry_price
            out.append(
                Position(
                    symbol=r.symbol,
                    qty=r.quantity,
                    avg_entry_price=r.entry_price,
                    current_price=price,
                    unrealized_pl=(price - r.entry_price) * r.quantity,
                    unrealized_plpc=price / r.entry_price - 1,
                )
            )
        return out

    async def get_account_info(self) -> Account:
        async with self._engine.connect() as conn:
            moved = (
                await conn.execute(
                    text(
                        "SELECT coalesce(sum(CASE side WHEN 'sell' THEN 1 ELSE -1 END "
                        "* filled_quantity * filled_price), 0) FROM agent_orders "
                        "WHERE book = :b AND filled_quantity > 0"
                    ),
                    {"b": self._book},
                )
            ).scalar()
        cash = self._start + float(moved or 0)
        equity = cash + sum(p.qty * p.current_price for p in await self.get_all_positions())
        return Account(
            equity=equity,
            buying_power=max(cash, 0.0),
            cash=cash,
            portfolio_value=equity,
            status="ACTIVE",
            account_id=self._book,
            account_number=None,
            multiplier=1.0,
            shorting_enabled=False,
        )

    async def place_order(
        self,
        symbol: str,
        side: str,
        quantity: float,
        order_type: str = "market",
        time_in_force: str = "day",
        *,
        client_order_id: str | None = None,
    ) -> dict[str, Any]:
        """Filled at once: at the quote when it is believable, else the last trade and a bit."""
        snap = (await self._prices([symbol])).get(symbol)
        last = snap and (snap.last_trade or snap.daily_close)
        if not snap or not last:
            return {"error": {"status": 422, "detail": f"{symbol}: no price"}}
        quote = snap.ask if side == "buy" else snap.bid
        believable = quote and abs(quote / last - 1) <= BELIEVABLE_SPREAD
        slipped = last * (1 + SLIPPAGE if side == "buy" else 1 - SLIPPAGE)
        order = {
            "id": f"sim-{uuid.uuid4().hex}",
            "client_order_id": client_order_id,
            "symbol": symbol,
            "side": side,
            "status": "filled",
            "filled_qty": quantity,
            "filled_avg_price": quote if believable else slipped,
        }
        self._orders[str(order["id"])] = order
        return order

    async def get_order_by_id(self, order_id: str) -> dict[str, Any]:
        return self._orders.get(order_id, {})

    async def get_order_by_client_id(self, client_order_id: str) -> dict[str, Any] | None:
        """None after a restart: an order that was not booked moved no money here."""
        return next(
            (o for o in self._orders.values() if o["client_order_id"] == client_order_id), None
        )

    async def cancel_order(self, symbol: str, order_id: str) -> dict[str, Any]:
        return {}

    async def stop_sales(self, trade: Any) -> list[FilledStop]:
        return []  # a simulated stop fills whole, and sync reports it

    async def sync(self, trades: Sequence[Any]) -> SyncResult:
        """The stops a broker would have filled: at the stop, or lower after a gap."""
        result = SyncResult()
        prices = {p.symbol: p.current_price for p in await self.get_all_positions()}
        for trade in trades:
            stop, price = stop_for(trade), prices.get(trade.symbol)
            if stop and price and price <= stop:
                result.filled[trade.id] = FilledStop(
                    trade.id,
                    f"sim-{uuid.uuid4().hex}",
                    min(price, stop) * (1 - SLIPPAGE),
                    float(trade.filled_quantity),
                )
        return result
