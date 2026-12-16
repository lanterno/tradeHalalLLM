"""A stop-loss resting at Alpaca for every open trade.

The position monitor enforces stops, but only while this process runs: a crash,
a deploy or a live restart waiting for its dated token leaves positions with
nothing under them. So each open trade also keeps a stop order at the broker.

``ProtectedBroker`` wraps the day trader's broker and does two things:

* :meth:`sync`, called by the monitor on every tick, makes the resting stops
  match the open trades: placed when missing, replaced when the trade's stop
  moved, cancelled when the trade is gone. Orders are day orders (Alpaca takes
  no other for a fraction of a share), so the next morning's first tick puts
  them back. It also reports the stops that filled, for the monitor to book.
* Every order for a symbol first lifts its resting stops. They reserve the
  shares, so a sell would be refused, and a buy beside a resting sell is
  refused as a wash trade. The stop may fill while it is being lifted, so a
  sell is measured again against what is held *after* that: **a stop that won
  the race must never turn the sell into a short.**

A trade the model gave no stop gets one ``BACKSTOP_PCT`` below its fill. That is
protection against a crash, not a trading rule: tighter default stops were
tested and were inconclusive (quant_trials 32 and 33), and the trade's own
record keeps saying it had no stop.
"""

from __future__ import annotations

import asyncio
import logging
import uuid
from collections import defaultdict
from collections.abc import Collection, Sequence
from dataclasses import dataclass, field
from typing import Any, Protocol

from halal_trader.core.long_only import clamp_sell_to_long
from halal_trader.core.num import to_float
from halal_trader.domain.models import Position
from halal_trader.domain.ports import Broker
from halal_trader.trading.executor import extract_order_id

logger = logging.getLogger(__name__)

BACKSTOP_PCT = 0.05
# A trailing stop moves a little on most ticks. The resting one follows once it
# is this far behind; the monitor enforces the exact figure meanwhile.
RESTATE_PCT = 0.002
_PREFIX = "stop-"
_FINAL = frozenset({"filled", "canceled", "expired", "rejected", "replaced", "done_for_day"})
_LIFT_TIMEOUT_S = 8.0
_LIFT_POLL_S = 0.25


class StopBroker(Broker, Protocol):
    """A broker that also takes stop orders and lists orders."""

    async def place_stop_order(
        self, symbol: str, quantity: float, stop_price: float, *, client_order_id: str
    ) -> Any: ...
    async def list_orders(
        self, *, status: str, symbols: Sequence[str] = ()
    ) -> list[dict[str, Any]]: ...


@dataclass(frozen=True, slots=True)
class FilledStop:
    trade_id: int
    order_id: str
    price: float
    quantity: float


@dataclass(slots=True)
class SyncResult:
    filled: dict[int, FilledStop] = field(default_factory=dict)
    # Symbols held without a resting stop after this pass.
    unprotected: list[str] = field(default_factory=list)


def stop_for(trade: Any) -> float | None:
    """Where the trade's resting stop belongs, to the cent."""
    if trade.stop_loss:
        return round(float(trade.stop_loss), 2)
    entry = trade.filled_price or trade.price
    return round(float(entry) * (1 - BACKSTOP_PCT), 2) if entry else None


def _trade_id(order: dict[str, Any]) -> int | None:
    """The trade a resting stop of ours protects; None for any other order."""
    client_id = str(order.get("client_order_id") or "")
    if not client_id.startswith(_PREFIX):
        return None
    number = client_id.removeprefix(_PREFIX).split("-")[0]
    return int(number) if number.isdigit() else None


class ProtectedBroker:
    """The day trader's broker, keeping a stop at Alpaca under every open trade."""

    def __init__(self, broker: StopBroker) -> None:
        self._broker = broker
        # One order operation at a time, so a tick cannot put a stop back
        # between a sell's lifting it and the sell itself.
        self._lock = asyncio.Lock()
        self._resting = True  # unknown until the first pass

    def __getattr__(self, name: str) -> Any:
        return getattr(self._broker, name)

    # ── Orders: lift the stops first ─────────────────────────────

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
        # Only a broker that takes the caller's id is given one (the REST one does).
        own_id = {} if client_order_id is None else {"client_order_id": client_order_id}
        async with self._lock:
            await self._lift(symbol)
            if side == "sell":
                clamp = clamp_sell_to_long(quantity, await self._held(symbol))
                if clamp.blocked:
                    return {"error": {"status": 409, "detail": f"{symbol}: nothing held to sell"}}
                quantity = clamp.quantity
            return await self._broker.place_order(
                symbol=symbol,
                side=side,
                quantity=quantity,
                order_type=order_type,
                time_in_force=time_in_force,
                **own_id,
            )

    async def close_position(self, symbol: str) -> Any:
        async with self._lock:
            await self._lift(symbol)
            return await self._broker.close_position(symbol)

    async def close_all_positions(self) -> Any:
        async with self._lock:
            # The bulk close cancels resting orders too, but a stop it has not
            # cancelled yet holds its shares and would keep them overnight.
            try:
                orders = await self._broker.list_orders(status="open")
                await self._cancel([o for o in orders if _trade_id(o) is not None], "all")
            except Exception as e:  # noqa: BLE001 -- the close must be tried whatever happened
                logger.warning("Stops not lifted before closing everything: %r", e)
            return await self._broker.close_all_positions()

    async def _held(self, symbol: str) -> float:
        for p in await self._broker.get_all_positions():
            if p.symbol.upper() == symbol.upper():
                return float(p.qty)
        return 0.0

    async def _lift(self, symbol: str) -> None:
        """Cancel the symbol's resting stops and wait until each is final."""
        orders = await self._broker.list_orders(status="open", symbols=[symbol])
        await self._cancel([o for o in orders if _trade_id(o) is not None], symbol)

    async def _cancel(self, orders: Sequence[dict[str, Any]], symbol: str) -> None:
        for order in orders:
            await self._broker.cancel_order(symbol, str(order["id"]))
        deadline = asyncio.get_running_loop().time() + _LIFT_TIMEOUT_S
        for order in orders:
            while True:
                now = await self._broker.get_order_by_id(str(order["id"]))
                if str(now.get("status") or "").lower() in _FINAL:
                    break
                if asyncio.get_running_loop().time() >= deadline:
                    raise RuntimeError(f"{symbol}: its resting stop would not cancel")
                await asyncio.sleep(_LIFT_POLL_S)

    # ── The monitor's pass ───────────────────────────────────────

    async def filled_stop(self, trade: Any) -> FilledStop | None:
        """The stop that sold this trade, if one did."""
        return next(iter(await self._stop_sales(trade, {"filled"})), None)

    async def stop_sales(self, trade: Any) -> list[FilledStop]:
        """Every sale by this trade's stops, those cancelled half-way included."""
        return await self._stop_sales(trade, _FINAL)

    async def _stop_sales(self, trade: Any, statuses: Collection[str]) -> list[FilledStop]:
        sales = []
        for order in await self._broker.list_orders(status="closed", symbols=[trade.symbol]):
            if _trade_id(order) != trade.id or str(order.get("status")).lower() not in statuses:
                continue
            price = to_float(order.get("filled_avg_price"))
            quantity = to_float(order.get("filled_qty"))
            if price and quantity:
                sales.append(FilledStop(trade.id, str(order["id"]), price, quantity))
        return sales

    async def sync(self, trades: Sequence[Any]) -> SyncResult:
        """Make the resting stops match ``trades``; report those that filled."""
        result = SyncResult()
        if not trades and not self._resting:
            return result
        async with self._lock:
            positions = {p.symbol.upper(): p for p in await self._broker.get_all_positions()}
            resting: dict[int, list[dict[str, Any]]] = defaultdict(list)
            for order in await self._broker.list_orders(status="open"):
                if (number := _trade_id(order)) is not None:
                    resting[number].append(order)
            left = {symbol: max(0.0, float(p.qty)) for symbol, p in positions.items()}
            for trade in trades:
                symbol = trade.symbol.upper()
                bought = float(trade.filled_quantity or trade.quantity or 0)
                # Nine decimals is all Alpaca takes; more is floating-point noise.
                quantity = round(min(bought, left.get(symbol, 0.0)), 9)
                left[symbol] = left.get(symbol, 0.0) - quantity
                mine = resting.pop(trade.id, [])
                if quantity < bought and not mine and (stop := await self.filled_stop(trade)):
                    result.filled[trade.id] = stop
                    left[symbol] += quantity  # those shares belong to another trade
                elif quantity > 0 and not await self._protect(
                    trade, quantity, positions[symbol], mine
                ):
                    result.unprotected.append(trade.symbol)
            # A stop whose trade is closed would sell shares bought later.
            for orders in resting.values():
                await self._cancel(orders, str(orders[0].get("symbol") or "?"))
        self._resting = bool(trades)
        return result

    async def _protect(
        self, trade: Any, quantity: float, position: Position, resting: list[dict[str, Any]]
    ) -> bool:
        """One resting stop for the trade, at its stop and for its shares."""
        stop = stop_for(trade)
        if stop is None:
            return bool(resting)
        if len(resting) == 1:
            at = to_float(resting[0].get("stop_price")) or 0.0
            same_size = abs((to_float(resting[0].get("qty")) or 0.0) - quantity) < 1e-6
            if same_size and abs(at / stop - 1) < RESTATE_PCT:
                return True
        if float(position.current_price or 0) <= stop:
            # Alpaca refuses a sell stop at or above the market. The monitor
            # acts on this price itself on this same tick.
            return bool(resting)
        await self._cancel(resting, trade.symbol)
        placed = await self._broker.place_stop_order(
            trade.symbol,
            quantity,
            stop,
            client_order_id=f"{_PREFIX}{trade.id}-{uuid.uuid4().hex[:12]}",
        )
        if extract_order_id(placed):
            logger.info("Resting stop for %s: %g at $%.2f", trade.symbol, quantity, stop)
            return True
        logger.warning(
            "Alpaca refused the resting stop for %s: %s", trade.symbol, str(placed)[:300]
        )
        return False
