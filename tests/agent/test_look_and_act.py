"""What the model can ask for: searches, filings, watches."""

from __future__ import annotations

from datetime import date
from typing import Any

import pytest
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
    for _ in range(MAX_WATCHES):
        await act.watch(ask)
    with pytest.raises(ToolError, match="the most allowed"):
        await act.watch(ask)
    assert await act.cancel_watch({"watch_id": 1}) == "cancelled"


async def test_a_date_watch_fires_on_its_day_only(engine: AsyncEngine) -> None:
    from sqlalchemy import text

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


def test_quarters_are_read_as_first_filed_with_growth_on_the_year() -> None:
    def q(start: str, end: str, value: float, filed: str) -> dict[str, Any]:
        return {"start": start, "end": end, "val": value, "filed": filed}

    facts = {
        "Revenues": {
            "units": {
                "USD": [
                    q("2025-07-01", "2025-09-30", 100, "2025-10-30"),
                    q("2025-01-01", "2025-09-30", 290, "2025-10-30"),  # nine months: not a quarter
                    q("2026-07-01", "2026-09-30", 136, "2026-10-30"),
                    q("2026-07-01", "2026-09-30", 999, "2027-10-30"),  # restated later
                ]
            }
        }
    }
    newest, before = quarterly(facts)
    assert (newest["revenue"], newest["growth"], newest["filed"]) == (136, 36.0, "2026-10-30")
    assert (before["end"], before["growth"]) == ("2025-09-30", None)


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
