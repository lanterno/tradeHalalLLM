"""The score: which days count, what a book had at work, and each side of the repair."""

from __future__ import annotations

from datetime import UTC, date, datetime
from typing import Any

import pytest
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncEngine

from halal_trader.agent.score import Book, compare, even_terms, score
from halal_trader.core.repair import Period, Repair
from halal_trader.portfolio.core_account import AGENT_BOOKS

EVE, D1, D2, D3 = date(2026, 12, 15), date(2026, 12, 16), date(2026, 12, 17), date(2026, 12, 18)
COPIES = [b for b in AGENT_BOOKS if b not in ("agent", "agent-twin")]


def _at(day: date, hour: int = 15, minute: int = 20) -> datetime:
    return datetime(day.year, day.month, day.day, hour, minute, 7, tzinfo=UTC)


async def _day(engine: AsyncEngine, book: str, day: date, start: float, end: float) -> None:
    async with engine.begin() as conn:
        await conn.execute(
            text(
                "INSERT INTO daily_pnl (account, date, starting_equity, ending_equity, "
                "realized_pnl, return_pct, trades_count) VALUES (:a, :d, :s, :e, 0, 0, 0)"
            ),
            {"a": book, "d": day.isoformat(), "s": start, "e": end},
        )


async def _sat(engine: AsyncEngine, book: str, day: date, prompt: str = "p1") -> None:
    async with engine.begin() as conn:
        await conn.execute(
            text(
                "INSERT INTO agent_sessions (book, day, kind, trigger, status, model, "
                "prompt_version, started_at, finished_at, turns, input_tokens, output_tokens, "
                "cache_read_tokens, cache_write_tokens, cost_usd) VALUES (:b, :d, 'scheduled', "
                "'10:20', 'done', 'm', :p, :t, :t, 1, 0, 0, 0, 0, 0.1)"
            ),
            {"b": book, "d": day, "p": prompt, "t": _at(day)},
        )


async def _order(
    engine: AsyncEngine, book: str, day: date, side: str, qty: float, price: float
) -> None:
    async with engine.begin() as conn:
        await conn.execute(
            text(
                "INSERT INTO agent_orders (book, client_order_id, submitted_at, symbol, side, "
                "quantity, est_price, status, filled_quantity, filled_price) VALUES (:b, "
                "gen_random_uuid()::text, :t, 'AAA', :s, :q, :p, 'filled', :q, :p)"
            ),
            {"b": book, "t": _at(day), "s": side, "q": qty, "p": price},
        )


async def _position(engine: AsyncEngine, book: str, day: date, qty: float, price: float) -> None:
    async with engine.begin() as conn:
        await conn.execute(
            text(
                "INSERT INTO agent_positions (book, symbol, opened_at, quantity, entry_price, "
                "initial_stop, stop_loss, review_on, thesis, invalidation, high_water) VALUES "
                "(:b, 'AAA', :t, :q, :p, :s, :s, :d, 't', 'i', :p)"
            ),
            {"b": book, "t": _at(day), "q": qty, "p": price, "s": 0.95 * price, "d": day},
        )


async def _bars(
    engine: AsyncEngine, symbol: str, adjustment: str, closes: dict[date, tuple[float, float]]
) -> None:
    async with engine.begin() as conn:
        for day, (opened, close) in closes.items():
            await conn.execute(
                text(
                    "INSERT INTO daily_bars (symbol, day, adjustment, open, high, low, close, "
                    "volume, fetched_at) VALUES (:s, :d, :a, :o, :c, :o, :c, 1, now())"
                ),
                {"s": symbol, "d": day, "a": adjustment, "o": opened, "c": close},
            )


async def _seed(engine: AsyncEngine) -> None:
    """The first pair from D1. The copies' books opened on D2, and first sat on D3."""
    for book, ends in (("agent", (101.0, 100.0, 103.0)), ("agent-twin", (100.0, 100.0, 101.0))):
        start = 100.0
        for day, end in zip((D1, D2, D3), ends, strict=True):
            await _day(engine, book, day, start, end)
            await _sat(engine, book, day)
            start = end
    for book in COPIES:
        await _day(engine, book, D2, 100.0, 100.0)
        await _day(engine, book, D3, 100.0, 102.0 if "twin" not in book else 100.0)
        await _sat(engine, book, D3)
    # Half of the agent's 100 went into AAA on its first day.
    await _order(engine, "agent", D1, "buy", 1.0, 50.0)
    await _position(engine, "agent", D1, 1.0, 50.0)
    await _bars(
        engine,
        "SPUS",
        "all",
        {EVE: (50.0, 50.0), D1: (52.0, 53.0), D2: (55.0, 56.0), D3: (56.0, 55.0)},
    )
    await _bars(
        engine,
        "SPUS",
        "raw",
        {EVE: (50.5, 50.5), D1: (52.5, 53.5), D2: (55.5, 56.5), D3: (56.0, 55.0)},
    )


def _book(books: list[Book], name: str) -> Book:
    return next(b for b in books if b.name == name)


async def test_a_copy_is_not_charged_the_day_before_it_first_sat(engine: AsyncEngine) -> None:
    """17 December 2026: the copies' books were opened, nobody sat, and SPUS rose 3.87%."""
    await _seed(engine)
    [whole] = (await score(engine, mark=Repair(None))).parts
    copy = _book(whole.books, "agent-2")
    assert (copy.since, copy.days, copy.return_pct) == (D3, 1, 2.0)
    assert copy.spus_pct == round(100 * (55 / 56 - 1), 2)  # D3 alone, from D2's close
    assert whole.pairs is not None
    assert (whole.pairs.since, whole.pairs.days) == (D3, 1)
    # The agent's own D3 (+3%) against its twin's (+1%), not their three days.
    assert whole.pairs.gaps == [2.0, 2.0, 2.0, 2.0, 2.0]


async def test_cash_is_told_apart_from_picking(engine: AsyncEngine) -> None:
    await _seed(engine)
    [whole] = (await score(engine, mark=Repair(None))).parts
    agent = _book(whole.books, "agent")
    assert agent.return_pct == 3.0
    # 50 in cash throughout: 51 of 101, 50 of 100 and 53 of 103 in stocks.
    assert agent.invested_pct == round(100 * (51 / 101 + 50 / 100 + 53 / 103) / 3, 1)
    # +1 on the 50 bought, -1 on 51, +3 on 50.
    assert agent.on_invested_pct == round(100 * (51 / 50 * 50 / 51 * 53 / 50 - 1), 2)
    held = (1 + 51 / 101 * (56 / 53 - 1)) * (1 + 50 / 100 * (55 / 56 - 1))
    assert agent.spus_as_invested_pct == round(100 * (held - 1), 2)  # nothing held before D1
    # The 50 bought on D1 as if held from that morning, when SPUS rose from 50 to 53.
    assert agent.spus_with_buys_pct == round(100 * (held * (1 + 0.5 * (53 / 50 - 1)) - 1), 2)
    assert agent.spus_pct == 10.0
    twin = _book(whole.books, "agent-twin-2")  # in cash throughout
    assert (twin.invested_pct, twin.on_invested_pct, twin.spus_as_invested_pct) == (0.0, None, 0.0)


async def test_the_index_is_shown_with_and_without_its_dividend_and_its_head_start(
    engine: AsyncEngine,
) -> None:
    await _seed(engine)
    [whole] = (await score(engine, mark=Repair(None))).parts
    [spus] = whole.indexes
    assert spus.return_pct == 10.0
    assert spus.price_pct == round(100 * (55 / 50.5 - 1), 2)
    assert spus.from_open_pct == round(100 * (55 / 52 - 1), 2)


async def test_a_day_whose_index_close_is_not_in_yet_waits(engine: AsyncEngine) -> None:
    await _seed(engine)
    async with engine.begin() as conn:
        await conn.execute(text("DELETE FROM daily_bars WHERE day = :d"), {"d": D3})
    [whole] = (await score(engine, mark=Repair(None))).parts
    assert (whole.through, whole.days, _book(whole.books, "agent").return_pct) == (D2, 2, 0.0)


async def test_each_side_of_the_repair_stands_alone(engine: AsyncEngine) -> None:
    await _seed(engine)
    await _sat(engine, "agent", D3, prompt="p2")
    s = await score(engine, mark=Repair(D3))
    whole, before, after = s.parts
    assert [p.name for p in s.parts] == ["all", "before", "after"] and s.days == whole.days == 3
    assert (before.since, before.through) == (D1, D2) and (after.since, after.days) == (D3, 1)
    assert _book(before.books, "agent").return_pct == 0.0
    agent = _book(after.books, "agent")
    assert agent.return_pct == 3.0
    # What it held at the close before the repair counts from the first day after it.
    assert agent.spus_as_invested_pct == round(100 * 0.5 * (55 / 56 - 1), 2)
    assert before.pairs is None and after.pairs is not None and after.pairs.since == D3
    bought = {t.book: t for t in after.trades}["agent"]
    assert bought.open == 0 and bought.prompts == ("p1", "p2")
    assert {t.book: t for t in before.trades}["agent"].open == 1


def test_a_book_that_never_sat_is_no_pair() -> None:
    books = {b: {D3: (100.0, 101.0)} for b in AGENT_BOOKS}
    sat = dict.fromkeys(AGENT_BOOKS, D3)
    got = compare(books, sat)
    assert got is not None and len(got.gaps) == 5
    del sat["agent-twin-5"]
    got = compare(books, sat)
    assert got is not None and len(got.gaps) == 4
    assert compare(books, sat, Period("after", first=date(2027, 1, 1))) is None


class _Market:
    """The whole market traded AAA at 49.00 on average in every minute."""

    def __init__(self) -> None:
        self.asked: list[datetime] = []

    async def minute_bars(
        self, symbol: str, *, start: datetime, end: datetime
    ) -> list[dict[str, Any]]:
        self.asked.append(start)
        return [{"t": start.isoformat(), "vw": 49.0}]

    async def cash_dividends(self, symbols: Any, *, start: date, end: date) -> list[dict[str, Any]]:
        return [
            {"symbol": "AAA", "ex_date": D3.isoformat(), "rate": 0.5},
            {"symbol": "AAA", "ex_date": D1.isoformat(), "rate": 9.0},  # bought that day: not due
        ]


async def test_the_first_pairs_gap_on_even_terms(engine: AsyncEngine) -> None:
    await _seed(engine)
    await _order(engine, "agent", D3, "buy", 1.0, 50.0)
    market = _Market()
    even = await even_terms(engine, market)
    assert even is not None and even.since == D3
    agent = even.terms["agent"]
    # Only the order inside the compared days, at the start of its own minute.
    assert market.asked == [_at(D3).replace(second=0)]
    assert (agent.buys, agent.buy_cost_bp) == (1, round(1e4 / 49, 1))
    assert agent.fills_pct == 1.0  # a dollar dearer, on a book of 100
    assert (agent.dividends_due, agent.dividends_credited, agent.dividends_pct) == (0.5, 0.0, 0.5)
    assert even.terms["agent-twin"].fills_pct == 0.0
    assert even.gaps[0] == 2.0 and even.even_gaps[0] == pytest.approx(3.5)
