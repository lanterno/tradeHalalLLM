"""A buy whose outcome the executor never learned is settled by the monitor."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import pytest
from sqlalchemy.ext.asyncio import AsyncEngine

from halal_trader.core.fills import FillResult
from halal_trader.db.repos.trades import TradeRepoImpl
from halal_trader.trading.unsettled import buy_order_id, settle_buys, status_of

SENT = datetime.now(UTC) - timedelta(minutes=10)


def _broker(found: Any) -> MagicMock:
    broker = MagicMock()
    broker.get_order_by_client_id = (
        AsyncMock(side_effect=found)
        if isinstance(found, Exception)
        else AsyncMock(return_value=found)
    )
    broker.cancel_order = AsyncMock()
    return broker


async def _left_open(engine: AsyncEngine, sent: datetime = SENT) -> tuple[TradeRepoImpl, int]:
    repo = TradeRepoImpl(engine, "live")
    trade_id = await repo.record_trade(
        "NVDA", "buy", 10, price=100.0, order_id="", submitted_at=sent, stop_loss=95.0
    )
    return repo, trade_id


async def test_a_filled_one_becomes_a_position_with_its_stop(engine: AsyncEngine) -> None:
    repo, trade_id = await _left_open(engine)
    broker = _broker({"id": "o1", "status": "filled", "filled_qty": "10", "filled_avg_price": "99"})

    assert await settle_buys(broker, repo, await repo.get_open_trades())

    broker.get_order_by_client_id.assert_awaited_once_with(buy_order_id(trade_id, SENT))
    [trade] = await repo.get_open_trades()
    assert (trade.status, trade.order_id, trade.filled_price) == ("filled", "o1", 99.0)
    assert trade.stop_loss == 95.0


async def test_one_alpaca_never_got_is_dropped(engine: AsyncEngine) -> None:
    repo, _ = await _left_open(engine)
    assert await settle_buys(_broker(None), repo, await repo.get_open_trades())
    assert await repo.get_open_trades() == []


async def test_no_answer_changes_nothing(engine: AsyncEngine) -> None:
    repo, _ = await _left_open(engine)
    assert not await settle_buys(_broker(OSError("down")), repo, await repo.get_open_trades())
    assert [t.status for t in await repo.get_open_trades()] == ["pending"]


async def test_one_still_working_is_cancelled_then_settled(engine: AsyncEngine) -> None:
    repo, _ = await _left_open(engine)
    order = {"id": "o1", "status": "partially_filled", "filled_qty": "4", "filled_avg_price": "99"}
    broker = _broker(order)
    assert not await settle_buys(broker, repo, await repo.get_open_trades())
    broker.cancel_order.assert_awaited_once_with("NVDA", "o1")

    order["status"] = "canceled"
    assert await settle_buys(broker, repo, await repo.get_open_trades())
    [trade] = await repo.get_open_trades()  # what filled is held, so it stays open
    assert (trade.status, trade.filled_quantity) == ("filled", 4.0)


async def test_a_buy_the_executor_is_still_settling_is_left_to_it(engine: AsyncEngine) -> None:
    repo, _ = await _left_open(engine, datetime.now(UTC))
    broker = _broker(None)
    assert not await settle_buys(broker, repo, await repo.get_open_trades())
    broker.get_order_by_client_id.assert_not_awaited()


async def test_a_trade_closed_meanwhile_stays_closed(engine: AsyncEngine) -> None:
    repo, trade_id = await _left_open(engine)
    await repo.close_trade(trade_id, 94.0, "stop_loss")
    await repo.settle_trade(
        trade_id,
        status="filled",
        order_id="o1",
        filled_at=SENT,
        filled_price=99.0,
        filled_quantity=10.0,
    )
    [row] = await repo.find_trades()
    assert (row["status"], row["filled_price"]) == ("closed", 99.0)


async def test_selling_part_of_a_buy_leaves_the_rest_open(engine: AsyncEngine) -> None:
    """Closing the whole buy on a partial sale left shares with no stop."""
    repo = TradeRepoImpl(engine, "live")
    for quantity in (1.0, 2.0):
        await repo.record_trade(
            "NVDA", "buy", quantity, status="filled", filled_quantity=quantity, filled_price=100.0
        )
    first, second = await repo.get_open_trades()

    await repo.close_open_trades_for_symbol("NVDA", 110.0, "llm_sell", 1.5)

    [rest] = await repo.get_open_trades()
    assert (rest.id, rest.filled_quantity) == (max(first.id, second.id), 1.5)
    rows = await repo.find_trades()
    assert sum(r["filled_quantity"] for r in rows) == pytest.approx(3.0)
    assert sorted(r["filled_quantity"] for r in rows if r["closed_at"]) == [0.5, 1.0]


@pytest.mark.parametrize(
    ("status", "quantity", "expected"),
    [
        ("filled", 1.0, "filled"),
        ("canceled", 0.4, "filled"),
        ("canceled", 0.0, "canceled"),
        ("expired", 0.0, "canceled"),
        ("rejected", 0.0, "rejected"),
        ("pending", 0.0, "pending"),
    ],
)
def test_any_share_bought_is_a_position(status: str, quantity: float, expected: str) -> None:
    fill = FillResult(status, "o", quantity, 1.0, SENT, None, {})
    assert status_of(fill) == expected
