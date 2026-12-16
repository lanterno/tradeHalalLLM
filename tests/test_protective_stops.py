"""The stop resting at Alpaca under every open trade (trading/protective_stops.py).

``FakeAlpaca`` keeps the three rules that make this delicate: a resting sell
reserves its shares, an order on the other side of it is a wash trade, and an
order may fill between the request to cancel it and the cancel.
"""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock

import pytest

from halal_trader.domain.models import Position
from halal_trader.trading.monitor import StockPositionMonitor
from halal_trader.trading.protective_stops import ProtectedBroker, stop_for


class FakeAlpaca:
    def __init__(self, **held: float) -> None:
        self.held: dict[str, float] = dict(held)
        self.price = 100.0
        self.orders: dict[str, dict[str, Any]] = {}
        self.fill_on_cancel = False
        self.calls: list[str] = []

    def _add(self, **order: Any) -> dict[str, Any]:
        order["id"] = f"o{len(self.orders) + 1}"
        self.orders[order["id"]] = order
        return order

    def _reserved(self, symbol: str) -> float:
        return sum(
            float(o["qty"])
            for o in self.orders.values()
            if o["symbol"] == symbol and o["status"] == "new"
        )

    def fill(self, order: dict[str, Any], price: float) -> None:
        order.update(status="filled", filled_avg_price=str(price), filled_qty=order["qty"])
        self.held[order["symbol"]] -= float(order["qty"])

    def resting(self) -> list[dict[str, Any]]:
        return [o for o in self.orders.values() if o["status"] == "new"]

    async def get_all_positions(self) -> list[Position]:
        return [
            Position(symbol=s, qty=q, avg_entry_price=100.0, current_price=self.price)
            for s, q in self.held.items()
            if q
        ]

    async def list_orders(self, *, status: str, symbols: Any = ()) -> list[dict[str, Any]]:
        return [
            dict(o)
            for o in self.orders.values()
            if (o["status"] == "new") == (status == "open")
            and (not symbols or o["symbol"] in symbols)
        ]

    async def get_order_by_id(self, order_id: str) -> dict[str, Any]:
        return dict(self.orders[order_id])

    async def cancel_order(self, symbol: str, order_id: str) -> dict[str, Any]:
        order = self.orders[order_id]
        self.calls.append(f"cancel {order_id}")
        if self.fill_on_cancel:
            self.fill(order, 94.9)
        elif order["status"] == "new":
            order["status"] = "canceled"
        return {}

    async def place_stop_order(
        self, symbol: str, quantity: float, stop_price: float, *, client_order_id: str
    ) -> Any:
        if quantity > self.held.get(symbol, 0.0) - self._reserved(symbol) + 1e-9:
            return {"error": "insufficient qty available for order"}
        return self._add(
            symbol=symbol,
            qty=str(quantity),
            stop_price=str(stop_price),
            client_order_id=client_order_id,
            status="new",
        )

    async def place_order(self, symbol: str, side: str, quantity: float, **_: Any) -> Any:
        self.calls.append(f"{side} {quantity:g}")
        if side == "buy" and self._reserved(symbol):
            return {"error": {"detail": {"code": 40310000}}}
        if side == "sell":
            free = self.held.get(symbol, 0.0) - self._reserved(symbol)
            assert quantity <= self.held.get(symbol, 0.0) + 1e-9, "this sell would open a short"
            if quantity > free + 1e-9:
                return {"error": "insufficient qty available for order"}
        self.held[symbol] = self.held.get(symbol, 0.0) + (quantity if side == "buy" else -quantity)
        return self._add(symbol=symbol, qty=str(quantity), client_order_id="x", status="filled")

    async def close_position(self, symbol: str) -> Any:
        return await self.place_order(symbol, "sell", self.held[symbol])

    async def close_all_positions(self) -> Any:
        assert not self.resting(), "shares still reserved by a stop"
        self.held.clear()
        return {"result": []}


def _trade(id: int = 1, symbol: str = "NVDA", qty: float = 10.0, **kw: Any) -> Any:
    values: dict[str, Any] = {
        "id": id,
        "symbol": symbol,
        "side": "buy",
        "quantity": qty,
        "filled_quantity": qty,
        "price": 100.0,
        "filled_price": 100.0,
        "stop_loss": 95.0,
        "target_price": None,
        "entry_type": None,
        "timestamp": None,
        "llm_reasoning": "",
        "high_water_price": None,
        "status": "filled",
        "submitted_at": None,
        "order_id": "b1",
    }
    return SimpleNamespace(**{**values, **kw})


async def test_a_new_trade_gets_a_resting_stop_once():
    alpaca = FakeAlpaca(NVDA=10)
    broker = ProtectedBroker(alpaca)
    for _ in range(3):
        result = await broker.sync([_trade()])
        assert result.unprotected == [] and not result.filled
    (stop,) = alpaca.orders.values()
    assert (stop["qty"], stop["stop_price"]) == ("10.0", "95.0")


def test_a_trade_without_a_stop_is_protected_five_percent_below_its_fill():
    assert stop_for(_trade(stop_loss=None)) == 95.0
    assert stop_for(_trade(stop_loss=None, filled_price=0.0, price=0.0)) is None


async def test_the_resting_stop_follows_a_raised_stop_but_not_every_cent():
    alpaca = FakeAlpaca(NVDA=10)
    broker = ProtectedBroker(alpaca)
    await broker.sync([_trade(stop_loss=95.0)])
    await broker.sync([_trade(stop_loss=95.1)])
    assert [o["stop_price"] for o in alpaca.resting()] == ["95.0"]
    await broker.sync([_trade(stop_loss=97.0)])
    assert [o["stop_price"] for o in alpaca.resting()] == ["97.0"]


async def test_fractions_and_two_trades_in_one_name_each_keep_their_own_stop():
    alpaca = FakeAlpaca(NVDA=0.03)
    broker = ProtectedBroker(alpaca)
    await broker.sync([_trade(1, qty=0.01), _trade(2, qty=0.02, stop_loss=90.0)])
    assert {(float(o["qty"]), o["stop_price"]) for o in alpaca.resting()} == {
        (0.01, "95.0"),
        (0.02, "90.0"),
    }


async def test_a_sell_lifts_the_stop_first():
    alpaca = FakeAlpaca(NVDA=10)
    broker = ProtectedBroker(alpaca)
    await broker.sync([_trade()])
    result = await broker.place_order("NVDA", "sell", 10)
    assert result["status"] == "filled" and alpaca.held["NVDA"] == 0
    assert alpaca.calls == ["cancel o1", "sell 10"]


async def test_a_stop_that_fills_while_lifted_never_becomes_a_short():
    alpaca = FakeAlpaca(NVDA=10)
    broker = ProtectedBroker(alpaca)
    await broker.sync([_trade()])
    alpaca.fill_on_cancel = True
    result = await broker.place_order("NVDA", "sell", 10)
    assert "error" in result and alpaca.held["NVDA"] == 0
    assert "sell 10" not in alpaca.calls


async def test_the_stop_of_one_trade_filling_mid_sell_shrinks_the_sell():
    alpaca = FakeAlpaca(NVDA=10)
    broker = ProtectedBroker(alpaca)
    await broker.sync([_trade(qty=4)])
    alpaca.fill_on_cancel = True
    await broker.place_order("NVDA", "sell", 10)
    assert alpaca.calls[-1] == "sell 6" and alpaca.held["NVDA"] == 0


async def test_a_buy_beside_a_resting_stop_is_not_a_wash_trade():
    alpaca = FakeAlpaca(NVDA=10)
    broker = ProtectedBroker(alpaca)
    await broker.sync([_trade()])
    assert (await broker.place_order("NVDA", "buy", 5))["status"] == "filled"
    await broker.sync([_trade(), _trade(2, qty=5)])
    assert sum(float(o["qty"]) for o in alpaca.resting()) == 15


async def test_closing_everything_lifts_every_stop():
    alpaca = FakeAlpaca(NVDA=10, MSFT=3)
    broker = ProtectedBroker(alpaca)
    await broker.sync([_trade(), _trade(2, "MSFT", 3)])
    await broker.close_all_positions()
    assert not alpaca.held


async def test_a_stop_without_its_trade_is_cancelled():
    alpaca = FakeAlpaca(NVDA=10)
    broker = ProtectedBroker(alpaca)
    await broker.sync([_trade()])
    await broker.sync([])
    assert alpaca.resting() == []


async def test_other_orders_are_left_alone():
    alpaca = FakeAlpaca(NVDA=10)
    alpaca._add(symbol="NVDA", qty="1", client_order_id="by-hand", status="new")
    broker = ProtectedBroker(alpaca)
    await broker.sync([_trade(qty=9)])
    await broker._lift("NVDA")
    assert [o["client_order_id"] for o in alpaca.resting()] == ["by-hand"]


async def test_a_refused_stop_is_reported_as_unprotected():
    alpaca = FakeAlpaca(NVDA=10)
    alpaca.place_stop_order = AsyncMock(return_value="422 refused")  # type: ignore[method-assign]
    result = await ProtectedBroker(alpaca).sync([_trade()])
    assert result.unprotected == ["NVDA"]


def _monitor(alpaca: FakeAlpaca, trades: list[Any]) -> tuple[StockPositionMonitor, Any]:
    repo = SimpleNamespace(
        get_open_trades=AsyncMock(return_value=trades),
        close_trade=AsyncMock(),
        record_trade=AsyncMock(),
        update_stock_trade_stop_loss=AsyncMock(),
    )
    stops = ProtectedBroker(alpaca)
    return StockPositionMonitor(mcp=stops, repo=repo, stops=stops), repo  # type: ignore[arg-type]


async def test_the_monitor_books_a_stop_that_filled_at_its_real_price():
    alpaca = FakeAlpaca(NVDA=10)
    trade = _trade()
    monitor, repo = _monitor(alpaca, [trade])
    assert await monitor._sync_stops([trade]) == ([trade], [])
    alpaca.fill(alpaca.resting()[0], 94.8)

    still_open, _ = await monitor._sync_stops([trade])

    assert still_open == []
    repo.close_trade.assert_awaited_once_with(1, exit_price=94.8, exit_reason="stop_loss")
    sold = repo.record_trade.await_args.kwargs
    assert (sold["side"], sold["filled_price"], sold["filled_quantity"]) == ("sell", 94.8, 10.0)


async def test_a_stop_that_fills_during_the_tick_is_booked_not_called_exhausted():
    alpaca = FakeAlpaca(NVDA=10)
    trade = _trade()
    monitor, repo = _monitor(alpaca, [trade])
    await monitor._sync_stops([trade])
    alpaca.fill(alpaca.resting()[0], 94.8)
    await monitor._check_trade(trade, 94.5)
    repo.close_trade.assert_awaited_once_with(1, exit_price=94.8, exit_reason="stop_loss")


async def test_a_broker_failure_leaves_the_stops_to_the_monitor():
    alpaca = FakeAlpaca(NVDA=10)
    trade = _trade()
    monitor, _ = _monitor(alpaca, [trade])
    alpaca.list_orders = AsyncMock(side_effect=RuntimeError("down"))  # type: ignore[method-assign]
    assert await monitor._sync_stops([trade]) == ([trade], ["NVDA"])


@pytest.mark.parametrize("status", ["canceled", "expired"])
async def test_only_a_filled_stop_counts_as_a_sale(status: str):
    alpaca = FakeAlpaca(NVDA=10)
    broker = ProtectedBroker(alpaca)
    await broker.sync([_trade()])
    alpaca.resting()[0]["status"] = status
    assert await broker.filled_stop(_trade()) is None
