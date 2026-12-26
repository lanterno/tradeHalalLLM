"""What the model can ask for: searches, filings, watches."""

from __future__ import annotations

from datetime import UTC, date, datetime, timedelta
from types import SimpleNamespace
from typing import Any

import pytest
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncEngine

from halal_trader.agent.act import MAX_WATCHES, Act
from halal_trader.agent.look import (
    Look,
    _passages,
    exhibits,
    quarterly,
    readable,
    unread_report,
)
from halal_trader.agent.toolbox import ToolError
from halal_trader.db.repos.quant_trials import QuantTrialRepoImpl
from halal_trader.market_hours import today_eastern
from tests.agent._support import FakeAlpaca, desk, market, new_session, order, panel

RULE = [{"feature": "ret_5", "op": "below", "value": -4}]


class _Nothing:
    async def news(self, *_: Any, **__: Any) -> list[Any]:
        return []


def _look(engine: AsyncEngine, **changes: Any) -> Look:
    p = panel(days=700)

    async def source() -> Any:
        return p

    values: dict[str, Any] = {
        "snapshots": FakeAlpaca().get_stock_snapshot,
        "news": _Nothing(),
        "filings": None,
        "book": "agent",
    }
    return Look(engine, source, **(values | changes))


async def test_a_search_returns_only_halal_names_in_the_order_asked(engine: AsyncEngine) -> None:
    got = await _look(engine).search_stocks(
        {
            "conditions": [{"feature": "ret_20", "op": "above", "value": -100}],
            "sort_by": "ret_20",
            "highest_first": True,
        }
    )
    rows = [line.split("\t") for line in got.splitlines()[2:]]
    returns = [float(r[2]) for r in rows]
    assert returns == sorted(returns, reverse=True) and len(rows) == 25
    assert not {"SPY", "SPUS"} & {r[0] for r in rows}


async def test_every_idea_tested_is_counted_and_raises_the_next_ones_bar(
    engine: AsyncEngine,
) -> None:
    look = _look(engine)
    ask = {"hypothesis": "h", "conditions": RULE, "hold_sessions": 5, "stop_pct": None}
    first, second = await look.test_idea(ask), await look.test_idea(ask)
    assert "tests_so_far: 1" in first and "tests_so_far: 2" in second
    assert "t_needed: 1.96" in first and "t_needed: 2.24" in second
    assert await QuantTrialRepoImpl(engine).count_trials(name_prefix="agent.") == 2
    assert "ret_5 below -4" in await look.my_record({})


async def test_a_bad_question_comes_back_as_an_answer_not_a_crash(engine: AsyncEngine) -> None:
    look = _look(engine)
    with pytest.raises(ToolError, match="never passed"):
        await look.price_history({"symbol": "JPM", "sessions": 5})
    with pytest.raises(ToolError, match="hold 1 to"):
        await look.test_idea(
            {"hypothesis": "h", "conditions": RULE, "hold_sessions": 500, "stop_pct": None}
        )


async def test_the_arms_hold_no_order_tool(engine: AsyncEngine) -> None:
    looking = {t.name for t in _look(engine, filings=object()).tools()}
    acting = {t.name for t in Act(desk(engine, FakeAlpaca()), 1).tools()}
    assert len(looking) == 8 and not looking & acting
    assert acting == {"buy", "close_position", "raise_stop", "watch", "cancel_watch", "finish"}


async def test_watches_are_for_names_it_may_buy_and_not_endless(engine: AsyncEngine) -> None:
    await market(engine, {"AAA": "halal", "BBB": "not_halal"})
    act = Act(desk(engine, FakeAlpaca()), await new_session(engine))
    ask = {"symbol": "AAA", "kind": "price_below", "level": 90.0, "days": 5, "note": "n"}
    with pytest.raises(ToolError, match="not watched"):
        await act.watch(ask | {"symbol": "BBB"})
    with pytest.raises(ToolError, match="already true"):
        await act.watch(ask | {"level": 101.0})
    with pytest.raises(ToolError, match="needs a level"):
        await act.watch(ask | {"level": None})
    for k in range(MAX_WATCHES):
        await act.watch(ask | {"level": 90.0 - k})
    with pytest.raises(ToolError, match="the most allowed"):
        await act.watch(ask | {"level": 50.0})
    assert await act.cancel_watch({"watch_id": 1}) == "cancelled"


async def test_the_same_watch_twice_takes_one_place(engine: AsyncEngine) -> None:
    """53 of the first 89 calls asked for a target the desk already watched, and the copies
    left no room for the filing watches wanted next."""
    await market(engine)
    d = desk(engine, FakeAlpaca())
    act = Act(d, await new_session(engine))
    o = order("AAA", target_price=120.0)
    bought = await act.buy({k: getattr(o, k) for k in o.__slots__})
    assert "target_watch: set at $120.00" in bought
    target = {"symbol": "AAA", "kind": "price_above", "level": 120.0, "days": 5, "note": "n"}
    assert (await act.watch(target)).startswith("already watched: watch 1 (its target)")
    filing = {"symbol": "AAA", "kind": "filing", "level": None, "days": 5, "note": "results"}
    first = await act.watch(filing)
    again = await act.watch(filing | {"days": 30})
    assert first.startswith("watching AAA") and "already watched" in again
    assert again.endswith(str(today_eastern() + timedelta(days=30)))  # and lasts as long as asked
    day = {"symbol": "AAA", "kind": "on_date", "level": None, "days": 5, "note": "n"}
    await act.watch(day)
    assert (await act.watch(day | {"days": 6})).startswith("watching")  # another day is another
    async with engine.connect() as conn:
        n = (await conn.execute(text("SELECT count(*) FROM agent_watches"))).scalar()
    assert n == 4


async def test_copies_set_before_do_not_fill_the_places(engine: AsyncEngine) -> None:
    await market(engine)
    act = Act(desk(engine, FakeAlpaca()), await new_session(engine))
    async with engine.begin() as conn:
        for _ in range(MAX_WATCHES):
            await conn.execute(
                text(
                    "INSERT INTO agent_watches (book, created_at, symbol, kind, level, due, note) "
                    "VALUES ('agent', now(), 'AAA', 'price_above', 150, :d, 'its target')"
                ),
                {"d": today_eastern() + timedelta(days=9)},
            )
    asked = {"symbol": "BBB", "kind": "filing", "level": None, "days": 5, "note": "n"}
    assert (await act.watch(asked)).startswith("watching BBB")


async def test_a_date_watch_fires_on_its_day_only(engine: AsyncEngine) -> None:
    await market(engine)
    d = desk(engine, FakeAlpaca())
    act = Act(d, await new_session(engine))
    await act.watch({"symbol": "AAA", "kind": "on_date", "level": None, "days": 3, "note": "n"})
    assert await d.due_watches() == []
    async with engine.begin() as conn:
        await conn.execute(text("UPDATE agent_watches SET due = due - 3"))
    assert [w.symbol for w in await d.due_watches()] == ["AAA"]


async def test_a_refused_order_tells_the_model_why(engine: AsyncEngine) -> None:
    await market(engine, {"BBB": "not_halal"})
    act = Act(desk(engine, FakeAlpaca()), await new_session(engine))
    o = order("BBB")
    with pytest.raises(ToolError, match="not bought: not halal"):
        await act.buy({k: getattr(o, k) for k in o.__slots__})


def test_the_press_release_is_found_whatever_it_is_called() -> None:
    cover = "nvda-20261117.htm"
    listed = [cover, "q3pr.htm", "q3cfo.htm", "R1.htm", "x-index.html", "a.xml", "logo.jpg"]
    assert exhibits(listed, cover) == ["q3cfo.htm", "q3pr.htm"]
    assert exhibits(["c.htm", "a.htm", "exhibit991q3.htm"], "c.htm")[0] == "exhibit991q3.htm"


def test_a_filing_is_read_as_text_with_its_table_rows_kept() -> None:
    raw = (
        "<style>p{}</style><p>Revenue &amp; growth</p>"
        "<table><tr><td>Revenue</td><td>$</td><td>5,116</td></tr></table>"
    )
    assert readable(raw) == "Revenue & growth\nRevenue | 5,116"


def _quarter(end: str, value: float, filed: str, accn: str, **more: Any) -> dict[str, Any]:
    start = (date.fromisoformat(end) - timedelta(days=91)).isoformat()
    return {"start": start, "end": end, "val": value, "filed": filed, "accn": accn} | more


def _revenue(*items: dict[str, Any]) -> dict[str, Any]:
    return {"Revenues": {"units": {"USD": list(items)}}}


def test_quarters_are_read_as_first_filed_with_growth_on_the_year() -> None:
    newest, before = quarterly(
        _revenue(
            _quarter("2025-09-30", 100, "2025-10-30", "a25"),
            _quarter("2025-09-30", 290, "2025-10-30", "a25", start="2025-01-01"),  # nine months
            _quarter("2025-09-30", 100, "2026-10-30", "a26"),
            _quarter("2026-09-30", 136, "2026-10-30", "a26"),
            _quarter("2026-09-30", 999, "2027-10-30", "a27"),  # restated later
        )
    )
    assert (newest["revenue"], newest["growth"], newest["filed"]) == (136, 36.0, "2026-10-30")
    assert (before["end"], before["growth"]) == ("2025-09-30", None)


def test_growth_is_between_the_two_columns_of_one_filing() -> None:
    """DD sold a business: its own year-earlier column says +4%, last year's filing -39%."""
    newest, before = quarterly(
        _revenue(
            _quarter("2025-09-30", 3072, "2025-11-06", "d25"),
            _quarter("2025-09-30", 1794, "2026-11-03", "d26"),
            _quarter("2026-09-30", 1868, "2026-11-03", "d26"),
        )
    )
    assert newest["growth"] == 4.1 and before["revenue"] == 3072


def test_a_figure_filed_before_its_period_ended_is_not_read() -> None:
    """BMI tagged a first quarter's sales with the dates of a third that had not happened."""
    newest, before = quarterly(
        _revenue(
            _quarter("2025-09-30", 222.2, "2025-04-18", "b1"),
            _quarter("2025-09-30", 235.7, "2025-10-22", "b2"),
            _quarter("2025-09-30", 235.7, "2026-10-23", "b3"),
            _quarter("2026-09-30", 235.9, "2026-10-23", "b3"),
        )
    )
    assert newest["growth"] == 0.1
    assert (before["revenue"], before["filed"]) == (235.7, "2025-10-22")


async def test_news_of_another_company_under_the_ticker_is_marked(engine: AsyncEngine) -> None:
    async with engine.begin() as conn:
        await conn.execute(
            text(
                "INSERT INTO market_assets (symbol, name, exchange, tradable, fractionable, "
                "status, synced_at) VALUES "
                "('ROP', 'Roper Technologies, Inc. Common Stock', 'NYSE', true, true, 'active', "
                "now())"
            )
        )

    def article(n: int, headline: str, source: str = "fiscal.ai") -> Any:
        return SimpleNamespace(
            headline=headline,
            summary="",
            source=source,
            symbols=("ROP",),
            created_at=datetime(2026, 12, 22, 14, n, tzinfo=UTC),
        )

    class Feed:
        async def news(self, *_: Any, **__: Any) -> list[Any]:
            return [
                *(article(k, f"Roche Wins Approval {k}") for k in range(20)),
                article(30, "Roper Technologies Raises Its Dividend"),
                article(31, "Roper Technologies Raises Its Dividend"),
                article(32, "PowerPlan Hosts a Conference", "benzinga"),
            ]

    said = await _look(engine, news=Feed()).news({"symbol": "ROP", "days": 5})
    assert "2 articles of the last 5 days name the company (Roper Technologies, Inc.)" in said
    assert "20 more under ROP do not name it" in said
    assert said.count("Raises Its Dividend") == 1 and said.count("Roche Wins") == 3
    assert said.index("Raises Its Dividend") < said.index("Roche Wins")
    assert "when the feed sent them" in said


async def test_todays_move_is_from_the_last_stored_close(engine: AsyncEngine) -> None:
    p = panel(days=700)

    async def source() -> Any:
        return p

    last = p.last_price("S00")
    assert last is not None
    # Seconds after the open a snapshot's "previous" close can be two sessions old.
    snap = {"S00": {"latestTrade": {"p": last * 1.02}, "prevDailyBar": {"c": last * 0.9}}}

    async def snapshots(_: str) -> Any:
        return snap

    look = Look(engine, source, snapshots=snapshots, news=_Nothing(), filings=None, book="agent")
    said = await look.price_history({"symbol": "S00", "sessions": 5})
    assert f"(+2.0% since the close of {p.as_of})" in said
    snap["S00"]["latestTrade"]["p"] = last / 4  # a split this morning, or a crash: not known
    assert "since the close" not in await look.price_history({"symbol": "S00", "sessions": 5})


def test_results_filed_the_evening_before_are_not_called_a_newer_report() -> None:
    assert not unread_report("2026-10-28", date(2026, 10, 29))
    assert not unread_report("2026-11-05", date(2026, 10, 29))  # the 10-Q came after the release
    assert unread_report("2026-10-28", date(2027, 2, 17))


def test_words_that_are_not_a_phrase_still_find_their_place_in_a_filing() -> None:
    body = (
        "Dupixent. " + "x " * 2000 + "Net sales of EYLEA HD and Dupixent increased." + " y" * 2000
    )
    got = _passages(body, "EYLEA HD Dupixent net sales increased")
    assert "EYLEA HD and Dupixent" in got and got.count("... ") == 1
    assert _passages(body, "net sales").startswith("... ")
    assert "does not appear" in _passages(body, "biosimilar competition")
