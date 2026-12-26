"""From a decision to the broker and back: gates, stops, crashes."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from typing import Any
from unittest.mock import AsyncMock

import pytest
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncEngine

from halal_trader.agent.desk import Desk
from halal_trader.agent.reins import Refused
from halal_trader.core.halt import set_halt
from halal_trader.data.alpaca_market import Split
from halal_trader.market_hours import today_eastern
from tests.agent._support import FakeAlpaca, desk, market, order, orders


async def test_a_buy_is_recorded_and_gets_its_resting_stop(engine: AsyncEngine) -> None:
    await market(engine)
    alpaca = FakeAlpaca()
    d = desk(engine, alpaca)

    got = await d.buy(order(), session_id=None)
    await d.tick()

    assert got["dollars"] == pytest.approx(10_000)
    [position] = await d.positions()
    assert (position.symbol, position.stop_loss, position.thesis) == ("AAA", 92.0, "it should rise")
    [stop] = alpaca.resting()
    assert (float(stop["qty"]), float(stop["stop_price"])) == (position.quantity, 92.0)


async def test_every_refusal_is_kept_with_its_reason(engine: AsyncEngine) -> None:
    await market(engine, {"AAA": "not_halal", "BBB": "halal"})
    alpaca = FakeAlpaca()
    d = desk(engine, alpaca)

    with pytest.raises(Refused, match="not halal"):
        await d.buy(order("AAA"), session_id=None)
    with pytest.raises(Refused, match="not halal"):
        await d.buy(order("ZZZ"), session_id=None)  # never screened

    assert alpaca.orders == {}
    assert [(r.status, r.symbol) for r in await orders(engine)] == [
        ("refused", "AAA"),
        ("refused", "ZZZ"),
    ]


async def test_an_old_screen_stops_buys_but_sells_nothing(engine: AsyncEngine) -> None:
    await market(engine)
    alpaca = FakeAlpaca()
    d = desk(engine, alpaca)
    await d.buy(order(), session_id=None)
    async with engine.begin() as conn:
        await conn.execute(text("UPDATE halal_screen_results SET as_of = as_of - 60"))

    with pytest.raises(Refused, match="not halal"):
        await d.buy(order("BBB"), session_id=None)
    await d.tick()
    assert [p.symbol for p in await d.positions()] == ["AAA"]


async def test_a_name_that_leaves_the_screen_is_sold_by_code_even_when_halted(
    engine: AsyncEngine,
) -> None:
    await market(engine, as_of=today_eastern() - timedelta(days=5))
    alpaca = FakeAlpaca()
    d = desk(engine, alpaca)
    await d.buy(order(), session_id=None)
    await d.tick()
    await set_halt(engine, reason="t", set_by="t")
    await market(engine, {"AAA": "not_halal", "BBB": "halal"})

    await d.tick()

    assert await d.positions() == [] and alpaca.resting() == []
    assert alpaca.held["AAA"] == pytest.approx(0)
    with pytest.raises(Refused, match="kill-switch"):
        await d.buy(order("BBB"), session_id=None)


async def test_the_stop_is_enforced_by_code_and_never_lowered(engine: AsyncEngine) -> None:
    await market(engine)
    alpaca = FakeAlpaca()
    d = desk(engine, alpaca)
    await d.buy(order(), session_id=None)

    alpaca.prices["AAA"] = 110.0
    await d.raise_stop("AAA", 104.0)
    with pytest.raises(Refused, match="only goes up"):
        await d.raise_stop("AAA", 95.0)
    with pytest.raises(Refused, match="too close"):
        await d.raise_stop("AAA", 109.9)

    alpaca.prices["AAA"] = 103.0
    await d.tick()
    assert await d.positions() == []
    sale = (await orders(engine))[-1]
    assert (sale.side, sale.filled_price, sale.detail["kind"]) == ("sell", 103.0, "stop")


async def test_a_stop_filled_at_the_broker_is_booked_once(engine: AsyncEngine) -> None:
    await market(engine)
    alpaca = FakeAlpaca()
    d = desk(engine, alpaca)
    await d.buy(order(), session_id=None)
    await d.tick()
    alpaca.hit_stop("AAA", 91.5)

    await d.tick()
    await d.tick()

    assert await d.positions() == [] and d.drift == []
    sales = [o for o in await orders(engine) if o.side == "sell"]
    assert [(s.status, s.filled_price) for s in sales] == [("filled", 91.5)]


async def test_an_order_whose_answer_was_lost_is_found_and_not_repeated(
    engine: AsyncEngine,
) -> None:
    await market(engine)
    alpaca = FakeAlpaca()
    alpaca.lose_reply = True
    d = desk(engine, alpaca)

    with pytest.raises(Refused, match="do not repeat"):
        await d.buy(order(), session_id=None)
    alpaca.lose_reply = False
    with pytest.raises(Refused, match="not known yet"):
        await d.buy(order("BBB"), session_id=None)

    await d.tick()
    assert [p.symbol for p in await d.positions()] == ["AAA"]
    assert d.drift == []


async def test_an_order_a_crash_left_unsent_is_dropped(engine: AsyncEngine) -> None:
    await market(engine)
    d = desk(engine, FakeAlpaca())
    await d._intend("AAA", "buy", 1.0, 100.0, None, None, {})
    async with engine.begin() as conn:
        await conn.execute(
            text("UPDATE agent_orders SET submitted_at = :t"),
            {"t": datetime.now(UTC) - timedelta(minutes=5)},
        )
    await d.tick()
    assert [o.status for o in await orders(engine)] == ["never_sent"]


async def test_a_partial_fill_is_held_at_what_filled(engine: AsyncEngine) -> None:
    await market(engine)
    alpaca = FakeAlpaca()
    alpaca.fill_share = 0.4
    d = desk(engine, alpaca)
    await d.buy(order(), session_id=None)
    [p] = await d.positions()
    assert p.quantity == pytest.approx(40) == pytest.approx(alpaca.held["AAA"])


async def test_holdings_we_did_not_record_stop_buying(engine: AsyncEngine) -> None:
    await market(engine)
    alpaca = FakeAlpaca()
    alpaca.held["BBB"], alpaca.cost["BBB"] = 5.0, 100.0
    with pytest.raises(Refused, match="do not match"):
        await desk(engine, alpaca).buy(order(), session_id=None)


async def test_the_day_is_measured_from_the_last_close(engine: AsyncEngine) -> None:
    """A 3% gap overnight is past the 2% daily limit before the first trade."""
    await market(engine)
    async with engine.begin() as conn:
        await conn.execute(
            text(
                "INSERT INTO daily_pnl (account, date, starting_equity, ending_equity, "
                "realized_pnl, return_pct, trades_count) "
                "VALUES ('agent', :d, 103000, 103100, 0, 0, 0)"
            ),
            {"d": (today_eastern() - timedelta(days=1)).isoformat()},
        )
    d = desk(engine, FakeAlpaca())
    with pytest.raises(Refused, match="today"):
        await d.buy(order(), session_id=None)
    assert not await d.day_is_closed()
    await d.end_day()
    assert await d.day_is_closed()


async def test_the_drawdown_breaker_is_the_books_own(engine: AsyncEngine) -> None:
    await market(engine)
    async with engine.begin() as conn:
        for k, equity in ((3, 112_000), (1, 100_000)):
            await conn.execute(
                text(
                    "INSERT INTO daily_pnl (account, date, starting_equity, ending_equity, "
                    "realized_pnl, return_pct, trades_count) VALUES ('agent', :d, :e, :e, 0, 0, 0)"
                ),
                {"d": (today_eastern() - timedelta(days=k)).isoformat(), "e": equity},
            )
    with pytest.raises(Refused, match="drawdown"):
        await desk(engine, FakeAlpaca()).buy(order(), session_id=None)


async def test_a_target_wakes_the_agent_and_ends_with_the_position(engine: AsyncEngine) -> None:
    await market(engine)
    alpaca = FakeAlpaca()
    d = desk(engine, alpaca)
    await d.buy(order(target_price=120.0), session_id=None)
    assert await d.due_watches() == []
    alpaca.prices["AAA"] = 121.0
    assert [(w.symbol, w.level) for w in await d.due_watches()] == [("AAA", 120.0)]
    assert await d.due_watches() == []  # once

    await d.buy(order("BBB", target_price=120.0), session_id=None)
    await d.close("BBB", kind="risk", reason="r", session_id=None)
    async with engine.connect() as conn:
        left = await conn.execute(text("SELECT 1 FROM agent_watches WHERE ended_at IS NULL"))
    assert left.first() is None


async def test_nothing_is_traded_while_the_market_is_closed(engine: AsyncEngine) -> None:
    await market(engine)
    d = desk(engine, FakeAlpaca())
    await d.buy(order(), session_id=None)
    d._is_open = lambda: False
    with pytest.raises(Refused, match="closed"):
        await d.buy(order("BBB"), session_id=None)
    with pytest.raises(Refused, match="closed"):
        await d.close("AAA", kind="risk", reason="r", session_id=None)


async def test_a_stop_cancelled_half_way_is_booked_for_what_it_sold(engine: AsyncEngine) -> None:
    await market(engine)
    alpaca = FakeAlpaca()
    d = desk(engine, alpaca)
    await d.buy(order(), session_id=None)
    await d.tick()
    [stop] = alpaca.resting()
    alpaca._fill(stop, 60.0, 92.0)  # still working when the agent sells

    await d.close("AAA", kind="thesis_broken", reason="it fell", session_id=None)
    await d.tick()
    await d.tick()

    assert await d.positions() == [] and d.drift == [] and alpaca.held["AAA"] == 0
    sales = [o for o in await orders(engine) if o.side == "sell"]
    assert sorted(s.filled_quantity for s in sales) == [40.0, 60.0]


async def test_a_crash_between_the_fill_and_the_record_loses_no_shares(
    engine: AsyncEngine, monkeypatch: pytest.MonkeyPatch
) -> None:
    await market(engine)
    alpaca = FakeAlpaca()
    d = desk(engine, alpaca)
    monkeypatch.setattr(d, "_book_buy", AsyncMock(side_effect=RuntimeError("killed")))
    with pytest.raises(RuntimeError):
        await d.buy(order(), session_id=None)
    async with engine.begin() as conn:
        await conn.execute(
            text("UPDATE agent_orders SET submitted_at = submitted_at - interval '5 minutes'")
        )

    restarted = desk(engine, alpaca)
    await restarted.tick()

    assert [p.quantity for p in await restarted.positions()] == [alpaca.held["AAA"]]
    assert restarted.drift == []


async def _held_since_yesterday(engine: AsyncEngine, alpaca: FakeAlpaca, splits: Any) -> Desk:
    d = desk(engine, alpaca)
    await d.buy(order(target_price=120.0), session_id=None)
    async with engine.begin() as conn:
        await conn.execute(
            text("UPDATE agent_positions SET opened_at = opened_at - interval '2 days'")
        )
    d._splits = splits
    return d


async def test_a_split_restates_the_holding_instead_of_selling_it(engine: AsyncEngine) -> None:
    await market(engine)
    alpaca = FakeAlpaca()
    splits = AsyncMock(return_value=[Split("AAA", today_eastern(), 4.0)])
    d = await _held_since_yesterday(engine, alpaca, splits)
    alpaca.held["AAA"] *= 4
    alpaca.prices["AAA"] = 25.0

    await d.tick()
    d._splits_seen = None  # a restart asks again
    await d.tick()

    [p] = await d.positions()
    assert (p.quantity, p.entry_price, p.stop_loss) == (400.0, 25.0, 23.0)
    assert d.drift == []
    assert [o["stop_price"] for o in alpaca.resting()] == ["23.0"]
    async with engine.connect() as conn:
        assert (await conn.execute(text("SELECT level FROM agent_watches"))).scalar() == 30.0


@pytest.mark.parametrize("ratio", [8.0, 0.1])
async def test_a_splits_late_shares_are_no_loss_and_no_drift(
    engine: AsyncEngine, ratio: float
) -> None:
    """SNDK split 8 for 1 on 20 November; the paper account entered the shares on the 30th."""
    await market(engine)
    alpaca = FakeAlpaca()
    splits = AsyncMock(return_value=[Split("AAA", today_eastern(), ratio)])
    d = await _held_since_yesterday(engine, alpaca, splits)
    before = (await d.state()).equity
    alpaca.prices["AAA"] = 100.0 / ratio  # and still the old count of shares

    await d.tick()

    state = await d.state()
    assert state.equity == pytest.approx(before) and d.drift == []
    assert state.heat == pytest.approx(100 * 8.0)
    # A process that starts after the close knows it too, and so does the day's record.
    restarted = desk(engine, alpaca)
    restarted._splits = splits
    assert (await restarted.state()).equity == pytest.approx(before)
    await restarted.end_day()
    [day] = await restarted._pnl.get_pnl_history(limit=1)
    assert day["ending_equity"] == pytest.approx(before)

    alpaca.held["AAA"] *= ratio  # the shares are entered: nothing is counted twice
    await d.tick()
    assert (await d.state()).equity == pytest.approx(before) and d.drift == []


async def test_a_difference_no_split_explains_is_still_drift(engine: AsyncEngine) -> None:
    await market(engine)
    alpaca = FakeAlpaca()
    splits = AsyncMock(return_value=[Split("AAA", today_eastern(), 8.0)])
    d = await _held_since_yesterday(engine, alpaca, splits)
    alpaca.prices["AAA"] = 12.5
    alpaca.held["AAA"] = 60.0  # of 100 before the split
    await d.tick()
    assert d.drift == ["AAA: broker 60, record 800"]
    with pytest.raises(Refused, match="do not match"):
        await d.buy(order("BBB"), session_id=None)


async def test_a_watch_that_came_true_says_what_happened(engine: AsyncEngine) -> None:
    await market(engine)
    alpaca = FakeAlpaca()
    d = desk(engine, alpaca)
    async with engine.begin() as conn:
        for kind, level in (("price_above", 110.0), ("filing", None)):
            await conn.execute(
                text(
                    "INSERT INTO agent_watches (book, created_at, symbol, kind, level, due, note) "
                    "VALUES ('agent', now() - interval '1 day', 'AAA', :k, :l, current_date + 9, "
                    "'look')"
                ),
                {"k": kind, "l": level},
            )
        await conn.execute(
            text(
                "INSERT INTO events (source, source_id, kind, symbol, published_at, seen_at, "
                "payload) VALUES ('sec', 'x', '8-k', 'AAA', now(), now(), "
                'CAST(\'{"items": ["2.02", "9.01"]}\' AS JSONB))'
            )
        )
    alpaca.prices["AAA"] = 112.5
    price, filing = [await d.what_happened(w) for w in await d.due_watches()]
    assert price == "AAA price_above $110.00: it is at $112.50 now (look)"
    assert filing.startswith("AAA filing: 8-K item 2.02, 9.01, ") and "New York (look)" in filing


async def test_a_split_like_fall_is_not_sold_while_splits_are_unknown(
    engine: AsyncEngine,
) -> None:
    await market(engine)
    alpaca = FakeAlpaca()
    d = await _held_since_yesterday(engine, alpaca, AsyncMock(side_effect=OSError("down")))
    alpaca.prices["AAA"] = 25.0
    await d.tick()
    assert len(await d.positions()) == 1
    alpaca.prices["AAA"] = 90.0  # an ordinary fall through the stop is still sold
    await d.tick()
    assert await d.positions() == []


async def test_a_stop_the_broker_keeps_refusing_is_reported(engine: AsyncEngine) -> None:
    await market(engine)
    alpaca = FakeAlpaca()
    alpaca.place_stop_order = AsyncMock(return_value={"error": "no"})  # type: ignore[method-assign]
    told = AsyncMock()
    d = desk(engine, alpaca)
    await d.buy(order(), session_id=None)
    d._tell = told
    for _ in range(3):
        await d.tick()
    told.assert_not_awaited()
    await d.tick()
    assert told.await_args.args[0] == "agent.stop.unprotected"
