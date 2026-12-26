"""The night's parts: reports read once, one part's failure alone, never in market hours."""

from __future__ import annotations

from datetime import UTC, date, datetime
from typing import Any

import pytest
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncEngine

from halal_trader.agent import runner as runner_module
from halal_trader.agent.runner import Runner
from halal_trader.core.heartbeat import RESEARCH, beat
from halal_trader.foresight import ledger, links, nightly
from halal_trader.foresight.ledger import ON_PAPER, Idea
from halal_trader.market_hours import MARKET_TZ
from tests.agent._support import panel
from tests.agent.test_sessions import _settings
from tests.foresight.test_night import Says

PAGE = "<p>Our largest customer is one: Walmart accounted for 31% of our net sales in 2021.</p>"


class Sec:
    def __init__(self, *, broken: bool = False) -> None:
        self.broken, self.asked = broken, 0

    async def filing_document(self, cik: int, accession: str, document: str) -> str:
        self.asked += 1
        if self.broken:
            raise OSError("down")
        return PAGE

    async def aclose(self) -> None: ...


async def _a_report(engine: AsyncEngine) -> None:
    at = datetime(2022, 2, 1, 21, tzinfo=UTC)
    async with engine.begin() as conn:
        await conn.execute(
            text(
                "INSERT INTO events (source, source_id, kind, symbol, published_at, seen_at, "
                "payload) VALUES ('edgar', 'edgar:1-22-3', '10-k', 'AAA', :at, :at, "
                'CAST(\'{"primary_doc": "a.htm"}\' AS JSONB))'
            ),
            {"at": at},
        )
        await conn.execute(
            text(
                "INSERT INTO halal_screen_results (symbol, cik, as_of, method, verdict, "
                "screened_at, reasons, metrics, sic_description) VALUES "
                "('AAA', 7, '2022-01-01', 'm', 'halal', :at, '[]', '{}', '')"
            ),
            {"at": at},
        )


async def test_a_report_is_read_once_and_a_failed_one_again(engine: AsyncEngine) -> None:
    await _a_report(engine)
    said = {
        "company": "Walmart",
        "role": "customer",
        "share_pct": 31,
        "quote": "Walmart accounted for 31% of our net sales",
    }
    llm: Any = Says(links=[said])
    assert await links.read_reports(engine, Sec(broken=True), llm) == (0, 1)  # type: ignore[arg-type]
    sec: Any = Sec()
    assert await links.read_reports(engine, sec, llm) == (1, 0)
    assert await links.read_reports(engine, sec, llm) == (0, 0) and sec.asked == 1
    (report,) = await links.reports(engine)
    assert report.symbol == "AAA" and report.links == (("Walmart", "customer", 31.0),)


async def test_a_report_that_names_nobody_is_read_too(engine: AsyncEngine) -> None:
    await _a_report(engine)
    assert await links.read_reports(engine, Sec(), Says(links=[])) == (1, 0)  # type: ignore[arg-type]
    (report,) = await links.reports(engine)
    assert report.links == () and await links.unread(engine) == []


async def test_one_part_that_fails_leaves_the_others_their_night(
    engine: AsyncEngine, monkeypatch: pytest.MonkeyPatch
) -> None:
    p = panel()
    alive = Idea("alive", "-ret_5", 5, "h", "w", "us")
    buried = Idea("buried", "ret_5", 5, "h", "w", "us")
    await ledger.record_idea(engine, alive, {}, through=p.as_of, verdict=ON_PAPER)
    await ledger.record_idea(engine, buried, {}, through=p.as_of, verdict="buried: x")

    async def fields(*_: Any) -> dict[str, Any]:
        return {"ret_5": p.feature("ret_5")}

    async def down(*_: Any, **__: Any) -> Any:
        raise OSError("no model today")

    monkeypatch.setattr(nightly, "load_fields", fields)
    monkeypatch.setattr(nightly, "create_agent_llm", lambda _: Says())
    monkeypatch.setattr(nightly.oracle, "forecast", down)
    monkeypatch.setattr(nightly.machine, "night", down)
    done = await nightly.run(engine, _settings(), p)
    assert done.forecast_by == ["alive"] and len(done.errors) == 2
    assert "failed" in done.line()
    wrote = await ledger.forecasts(engine)
    assert list(wrote) == [("alive", 5)] and len(wrote["alive", 5][p.as_of]) == 40


async def test_the_night_starts_once_and_never_while_the_market_is_open(
    engine: AsyncEngine, monkeypatch: pytest.MonkeyPatch
) -> None:
    r = Runner(engine, _settings())
    nights: list[tuple[date, bool]] = []

    async def newest(_: Any) -> date:
        return date(2026, 12, 16)

    async def foresee(evening_finished: bool) -> None:
        nights.append((date(2026, 12, 16), evening_finished))

    monkeypatch.setattr(runner_module, "newest_bar_day", newest)
    monkeypatch.setattr(r, "_foresee", foresee)
    evening = datetime(2026, 12, 16, 20, 31, tzinfo=MARKET_TZ)
    monkeypatch.setattr(runner_module, "now_eastern", lambda: evening)

    async def look(*, market_open: bool) -> None:
        monkeypatch.setattr(runner_module, "is_market_open_local", lambda: market_open)
        r._looked_for_bars = -1e9
        await r._maybe_foresee()
        if r._night:
            await r._night

    await look(market_open=True)
    assert nights == []
    # The evening's bars are not in yet: the newest day's session to come is already over.
    late = datetime(2026, 12, 17, 16, 33, tzinfo=MARKET_TZ)
    with monkeypatch.context() as m:
        m.setattr(ledger, "now_eastern", lambda: late)
        await look(market_open=False)
    assert nights == []
    # The bars are in, and the day's news and filings are still being fetched.
    await beat(engine, RESEARCH, now=datetime(2026, 12, 15, 20, 36, tzinfo=MARKET_TZ))
    await look(market_open=False)
    assert nights == []
    await beat(engine, RESEARCH, now=datetime(2026, 12, 16, 20, 37, tzinfo=MARKET_TZ))
    await look(market_open=False)  # and the looks before have not used the day up
    await look(market_open=False)
    assert nights == [(date(2026, 12, 16), True)]


async def test_an_evening_run_that_never_finishes_does_not_cost_the_night(
    engine: AsyncEngine, monkeypatch: pytest.MonkeyPatch
) -> None:
    r = Runner(engine, _settings())
    nights: list[bool] = []

    async def newest(_: Any) -> date:
        return date(2026, 12, 18)  # a Friday

    async def foresee(evening_finished: bool) -> None:
        nights.append(evening_finished)

    monkeypatch.setattr(runner_module, "newest_bar_day", newest)
    monkeypatch.setattr(runner_module, "is_market_open_local", lambda: False)
    monkeypatch.setattr(r, "_foresee", foresee)
    for at, expected in ((3, []), (4, [False])):
        clock = datetime(2026, 12, 19, at, 0, tzinfo=MARKET_TZ)
        monkeypatch.setattr(runner_module, "now_eastern", lambda clock=clock: clock)
        r._looked_for_bars = -1e9
        await r._maybe_foresee()
        if r._night:
            await r._night
        assert nights == expected


async def test_a_night_without_the_evening_run_says_so(
    engine: AsyncEngine, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def fields(*_: Any) -> dict[str, Any]:
        return {}

    monkeypatch.setattr(nightly, "load_fields", fields)
    monkeypatch.setattr(nightly, "create_agent_llm", lambda _: Says())
    monkeypatch.setattr(ledger, "in_time", lambda _: False)
    p = panel(days=80)
    done = await nightly.run(engine, _settings(), p, invent=False, evening_finished=False)
    assert "news and filings may be missing" in done.line()


async def test_a_late_night_asks_claude_for_no_forecast(
    engine: AsyncEngine, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def fields(*_: Any) -> dict[str, Any]:
        return {}

    monkeypatch.setattr(nightly, "load_fields", fields)
    monkeypatch.setattr(nightly, "create_agent_llm", lambda _: Says())
    monkeypatch.setattr(ledger, "in_time", lambda _: False)
    done = await nightly.run(engine, _settings(), panel(days=80), invent=False)
    assert done.forecast_by == [] and "has opened" in done.line()
