"""The loop and the process: what ends a session, and what starts one."""

from __future__ import annotations

from dataclasses import replace
from datetime import date, datetime, timedelta
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock

import pytest
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncEngine

from halal_trader.agent import briefing, kept, loop, runner
from halal_trader.agent.runner import Quotes, Runner, Seat, own_keys_problem
from halal_trader.agent.score import compare, score
from halal_trader.agent.sim import SimBroker
from halal_trader.agent.toolbox import ToolError, define, string
from halal_trader.config import AgentSettings, AlpacaSettings, CoreSettings, LLMSettings, Settings
from halal_trader.core.heartbeat import AGENT_PROCESS, assess, read_beats
from halal_trader.core.llm.base import CallUsage
from halal_trader.events.daily import FILINGS_AGAIN, FILINGS_OF
from halal_trader.market_hours import MARKET_TZ, today_eastern
from halal_trader.portfolio.core_account import AGENT_BOOKS, AGENT_PAIRS
from tests.agent._support import FakeAlpaca, desk, market, new_session, order, panel


def says(words: str) -> SimpleNamespace:
    return SimpleNamespace(type="text", text=words)


def calls(name: str, **args: Any) -> SimpleNamespace:
    return SimpleNamespace(type="tool_use", id=f"id-{name}", name=name, input=args)


class FakeClaude:
    """Answers from a script; the last answer repeats."""

    model = "claude-test"

    def __init__(self, *replies: list[Any], cost: float = 0.01) -> None:
        self.replies, self.cost = list(replies), cost
        self.seen: list[list[dict[str, Any]]] = []
        self.last_usage = CallUsage()

    async def converse(self, messages: list[dict[str, Any]], **_: Any) -> Any:
        self.seen.append([dict(m) for m in messages])
        self.last_usage = CallUsage(input_tokens=10, output_tokens=5, cost_usd=self.cost)
        reply = self.replies.pop(0) if len(self.replies) > 1 else self.replies[0]
        return SimpleNamespace(content=reply)


async def _finish(_: dict[str, Any]) -> str:
    return "finished"


async def _broken(_: dict[str, Any]) -> str:
    raise RuntimeError("source down")


async def _no(_: dict[str, Any]) -> str:
    raise ToolError("not that")


TOOLS = [
    define("finish", "", _finish, summary=string("")),
    define("broken", "", _broken),
    define("no", "", _no),
]


async def _run(engine: AsyncEngine, llm: FakeClaude, **limits: Any) -> Any:
    row = await loop.open_session(
        engine, book="agent", kind="manual", trigger="t", model="m", prompt_version="p"
    )
    values = {"max_turns": 10, "usd_cap": 1.0} | limits
    return await loop.run(
        engine,
        llm,  # type: ignore[arg-type]
        row,
        system="s",
        briefing="b",
        tools=TOOLS,
        **values,
    )


async def test_a_session_ends_with_its_summary_and_every_step_is_kept(engine: AsyncEngine) -> None:
    llm = FakeClaude(
        [says("looking"), calls("broken"), calls("no")], [calls("finish", summary="S")]
    )
    row = await _run(engine, llm)
    assert (row.status, row.summary, row.turns) == ("done", "S", 2)
    assert row.cost_usd == pytest.approx(0.02)
    results = llm.seen[1][-1]["content"]
    assert [(r["is_error"], r["tool_use_id"]) for r in results] == [
        (True, "id-broken"),
        (True, "id-no"),
    ]
    assert "source down" not in results[0]["content"] and results[1]["content"] == "not that"
    async with engine.connect() as conn:
        steps = (
            await conn.execute(text("SELECT tool, is_error FROM agent_steps ORDER BY seq"))
        ).all()
    assert [tuple(s) for s in steps] == [
        (None, False),
        ("broken", True),
        ("no", True),
        ("finish", False),
    ]


async def test_the_conversation_only_grows(engine: AsyncEngine) -> None:
    """Claude refuses a replayed thinking block whose earlier messages changed."""
    llm = FakeClaude([calls("no")], [calls("no")], [calls("finish", summary="S")])
    await _run(engine, llm)
    for before, after in zip(llm.seen, llm.seen[1:], strict=False):
        assert after[: len(before)] == before


async def test_money_and_turns_end_a_session_that_will_not_end_itself(engine: AsyncEngine) -> None:
    dear = await _run(engine, FakeClaude([calls("no")], cost=0.3), usd_cap=0.75)
    assert (dear.status, dear.turns) == ("out_of_budget", 3)
    long = await _run(engine, FakeClaude([calls("no")]), max_turns=4)
    assert (long.status, long.turns) == ("out_of_turns", 4)


async def test_a_model_that_stops_talking_is_asked_once(engine: AsyncEngine) -> None:
    row = await _run(engine, FakeClaude([says("nothing to do")]))
    assert (row.status, row.turns, row.summary) == ("done", 2, "nothing to do")


async def test_a_failed_call_is_the_sessions_status(engine: AsyncEngine) -> None:
    llm = FakeClaude([])
    llm.converse = AsyncMock(side_effect=RuntimeError("overloaded"))  # type: ignore[method-assign]
    row = await _run(engine, llm)
    assert row.status == "failed" and "overloaded" in row.error and row.finished_at


# ── when it sits down ──────────────────────────────────────────────


def _settings(**agent: Any) -> Settings:
    return Settings(
        agent=AgentSettings(alpaca_api_key="ak", alpaca_secret_key="as", **agent),
        alpaca=AlpacaSettings(api_key="dk", secret_key="ds"),
        llm=LLMSettings(model="claude-opus-5-5", claude={"api_key": "x"}),
    )


def _at(hour: int, minute: int) -> datetime:
    return datetime.combine(today_eastern(), datetime.min.time(), MARKET_TZ).replace(
        hour=hour, minute=minute
    )


def _seat(r: Runner, engine: AsyncEngine) -> Seat:
    return Seat(desk(engine, FakeAlpaca()), FakeClaude([]), "s", "p", None)  # type: ignore[arg-type]


async def test_each_slot_runs_once_and_a_late_start_runs_only_the_newest(
    engine: AsyncEngine,
) -> None:
    r = Runner(engine, _settings())
    seat = _seat(r, engine)
    assert await r._due(seat, _at(10, 0)) is None
    assert await r._due(seat, _at(10, 25)) == ("scheduled", "10:20")
    assert await r._due(seat, _at(15, 0)) == ("scheduled", "14:50")
    await new_session(engine, trigger="10:20")
    assert await r._due(seat, _at(10, 30)) is None
    assert await r._due(seat, _at(14, 55)) == ("scheduled", "14:50")


async def test_a_failed_session_is_tried_once_more_after_a_while(engine: AsyncEngine) -> None:
    r = Runner(engine, _settings())
    seat = _seat(r, engine)
    await new_session(engine, trigger="10:20", status="failed")
    async with engine.begin() as conn:
        await conn.execute(text("UPDATE agent_sessions SET started_at = :t"), {"t": _at(10, 20)})
    assert await r._due(seat, _at(10, 22)) is None
    assert await r._due(seat, _at(10, 30)) == ("scheduled", "10:20")
    await new_session(engine, trigger="10:20", status="failed")
    assert await r._due(seat, _at(10, 50)) is None


async def test_wakes_are_few_and_stop_when_the_month_runs_ahead(engine: AsyncEngine) -> None:
    r = Runner(engine, _settings())
    seat = _seat(r, engine)
    await new_session(engine, trigger="10:20")
    seat.waiting = ["AAA price_above $120.00 (n)"]
    assert await r._due(seat, _at(12, 0)) == ("wake", seat.waiting[0])

    async with engine.begin() as conn:
        await conn.execute(
            text(
                "INSERT INTO llm_spend (day, consumer, calls, spent_usd) "
                "VALUES ((now() AT TIME ZONE 'utc')::date, 'agent', 1, 74.9)"
            )
        )
    if today_eastern().day < 25:
        assert await r._due(seat, _at(12, 0)) is None and seat.waiting == []

    async with engine.begin() as conn:
        await conn.execute(text("DELETE FROM llm_spend"))
    for _ in range(2):
        await new_session(engine, kind="wake", trigger="w")
    seat.waiting = ["again"]
    assert await r._due(seat, _at(12, 0)) is None


async def test_it_will_not_run_on_anothers_account(engine: AsyncEngine) -> None:
    s = _settings()
    assert own_keys_problem(s) is None
    for shared in (
        s.model_copy(update={"alpaca": AlpacaSettings(api_key="ak", secret_key="")}),
        s.model_copy(update={"core": CoreSettings(alpaca_api_key="ak", alpaca_secret_key="")}),
    ):
        assert "another strategy" in (own_keys_problem(shared) or "")
    assert "not set" in (own_keys_problem(Settings()) or "")


async def test_without_keys_it_idles_and_says_so(
    engine: AsyncEngine, monkeypatch: pytest.MonkeyPatch
) -> None:
    import asyncio

    task = asyncio.create_task(runner.serve(engine, Settings()))
    for _ in range(100):
        await asyncio.sleep(0.02)
        if AGENT_PROCESS in (beats := await read_beats(engine)):
            break
    task.cancel()
    now = beats[AGENT_PROCESS].beat_at + timedelta(days=3)
    assert assess(beats, now=now, cycles_due=False)[AGENT_PROCESS].status == "disabled"


async def test_only_one_agent_runs_on_a_database(engine: AsyncEngine) -> None:
    first = await runner._take_lock(engine)
    assert await runner._holds_lock(first)
    with pytest.raises(RuntimeError, match="another agent"):
        await runner._take_lock(engine)
    await first.invalidate()
    second = await runner._take_lock(engine)
    await second.invalidate()


# ── the twin, the page and the scoreboard ──────────────────────────


async def test_the_twin_trades_real_prices_with_no_account_and_survives_a_restart(
    engine: AsyncEngine,
) -> None:
    from halal_trader.agent.desk import Desk

    await market(engine)
    prices = FakeAlpaca()

    def twin() -> Desk:
        broker = SimBroker(engine, "agent-twin", prices.get_stock_snapshot, start_equity=100_000)
        return Desk(engine, "agent-twin", broker, AgentSettings(), is_open=lambda: True)

    await twin().buy(order(), session_id=None)
    again = twin()
    prices.prices["AAA"] = 91.0
    await again.tick()
    assert await again.positions() == [] and again.drift == []
    equity = (await again.broker.get_account_info()).equity
    assert 99_000 < equity < 99_110  # 9% of $10,000, and a little slippage
    assert prices.orders == {}  # nothing reached the real account


async def test_the_page_says_what_code_sold_and_what_the_agent_last_wrote(
    engine: AsyncEngine, monkeypatch: pytest.MonkeyPatch
) -> None:
    await market(engine)
    alpaca = FakeAlpaca()
    d = desk(engine, alpaca)
    sid = await new_session(engine, summary="waiting for results")
    await d.buy(order(), session_id=sid)
    await d.buy(order("BBB"), session_id=sid)
    alpaca.prices["AAA"] = 90.0
    await d.tick()
    page = await briefing.write(d, panel(days=400), why="it is your 10:20 session")
    assert "Sold by code since you last sat down: AAA" in page
    assert "- BBB (" in page and "Wrong if: it falls" in page
    assert "waiting for results" in page
    assert len(briefing.page(panel(days=400), {"S01"}).splitlines()) >= 40


async def test_both_books_are_told_of_what_they_watch_and_who_has_just_reported(
    engine: AsyncEngine,
) -> None:
    """A twin was woken for SNPS with a page that had no SNPS on it."""
    await market(engine)
    p = panel(days=400)
    p.company = [*range(1, 41), None, None]
    alpaca = FakeAlpaca(AAA=100.0, S00=1.0)
    last = p.last_price("S00")
    assert last is not None
    alpaca.prices["S00"] = last * 0.95
    d = desk(engine, alpaca)
    await new_session(engine, summary="waiting")
    evening = datetime.combine(p.as_of, datetime.min.time(), MARKET_TZ).replace(hour=17)
    async with engine.begin() as conn:
        await conn.execute(
            text(
                "INSERT INTO agent_watches (book, created_at, symbol, kind, level, due, note, "
                "fired_at, ended_at) VALUES ('agent', now(), 'S00', 'price_below', 45, "
                "current_date, 'buy it', now(), now())"
            )
        )
        for symbol, at in (("S01", evening), ("S02", evening - timedelta(hours=9))):
            await conn.execute(
                text(
                    "INSERT INTO events (source, source_id, kind, symbol, published_at, seen_at, "
                    "payload) VALUES ('sec', :s, '8-k', :s, :at, :at, "
                    'CAST(\'{"items": ["2.02"]}\' AS JSONB))'
                ),
                {"s": symbol, "at": at},
            )
    page = await briefing.write(d, p, why="w")
    # Nobody was read since that close: S01's is known, and no "none" for the others.
    assert "is not known: the filings were last read at no known time." in page
    assert "in no figure here yet: S01 (" in page
    await _read(engine, evening - timedelta(hours=2), range(1, 41))
    page = await briefing.write(d, p, why="w")
    assert f"is not known: the filings were last read {evening:%a %d %b} 15:00 New York." in page
    assert "Results filed with the SEC since" not in page

    await _read(engine, evening + timedelta(hours=3), range(3, 41))
    page = await briefing.write(d, p, why="w")
    assert f"(read {evening:%a %d %b} 20:00 New York): S01 (" in page
    # What the book watches is named first.
    assert "Not known for 2 of 40 companies" in page and "since then: S00, S01." in page
    await _read(engine, evening + timedelta(hours=3), range(1, 41))
    page = await briefing.write(d, p, why="w")
    assert "Not known for" not in page
    # S02 filed before that day's close, so its figures hold it already.
    assert "no figure here shows yet" in page and f": S01 ({evening:%a %d %b} 17:00)." in page
    assert f"now ${last * 0.95:,.2f} (-5.0% since the close of {p.as_of}). buy it" in page
    assert "0% invested" in page and "about 71% of equity" in page
    assert await briefing.on_its_mind(d) == {"S00"}
    thin = replace(p, volume=p.volume.copy(), _cache={})
    thin.volume[0] = 1.0  # not among the most traded, and on the page all the same
    assert "\nS00\t" in briefing.page(thin, {"S00"})
    assert "\nS00\t" not in briefing.page(thin, set())


async def _read(engine: AsyncEngine, at: datetime, ciks: Any) -> None:
    async with engine.begin() as conn:
        for cik in ciks:
            await conn.execute(
                text(
                    "INSERT INTO backfill_progress (task, unit, items, done_at) "
                    "VALUES (:t, :u, 0, :at) ON CONFLICT (task, unit) DO UPDATE SET done_at = :at"
                ),
                {"t": FILINGS_OF, "u": str(cik), "at": at},
            )


async def test_a_filing_stored_after_the_figures_were_made_is_named(engine: AsyncEngine) -> None:
    """EDGAR refused in the evening and answered in the morning."""
    await market(engine)
    p = panel(days=400)
    p.company = [*range(1, 41), None, None]
    p.results = p.results.copy()
    p.results[1, 300:] = False  # S01's figures know of no results for 100 sessions
    noon = datetime.combine(p.as_of, datetime.min.time(), MARKET_TZ).replace(hour=12)
    async with engine.begin() as conn:
        for symbol in ("S01", "S02"):
            await conn.execute(
                text(
                    "INSERT INTO events (source, source_id, kind, symbol, published_at, seen_at, "
                    "payload) VALUES ('sec', :s, '8-k', :s, :at, :at, "
                    'CAST(\'{"items": ["2.02"]}\' AS JSONB))'
                ),
                {"s": symbol, "at": noon},
            )
    await _read(engine, noon + timedelta(hours=22), range(1, 41))
    page = await briefing.write(desk(engine, FakeAlpaca()), p, why="w")
    assert "New York): none. Filed before that close" in page
    assert f"too late for the figures here: S01 ({noon:%a %d %b} 12:00)." in page


async def test_results_days_say_for_how_many_companies_they_are_old() -> None:
    p = panel(days=400)
    p.company = [*range(1, 41), None, None]
    evening = datetime.combine(p.as_of, datetime.min.time(), MARKET_TZ).replace(hour=20)
    p.filings_read = evening
    p.read_at = dict.fromkeys(range(1, 41), evening)
    assert "last read before that close" not in briefing.market(p)
    p.read_at[7] = evening - timedelta(days=1)
    del p.read_at[8]
    assert "For 2 of 40 companies they were last read before that close" in briefing.market(p)


async def test_a_wake_just_before_a_session_is_left_to_that_session(engine: AsyncEngine) -> None:
    """An 8-K read at 10:05 for the 10:20 session woke the book at 10:08: two sittings on one
    filing, twelve minutes apart, and one of the day's two wakes gone."""
    r = Runner(engine, _settings())
    seat = _seat(r, engine)
    seat.waiting = ["WATCH filing: 8-K item 2.02"]
    assert await r._due(seat, _at(10, 4)) == ("wake", seat.waiting[0])
    assert await r._due(seat, _at(10, 5)) is None
    assert await r._due(seat, _at(10, 19)) is None and seat.waiting
    assert await r._due(seat, _at(10, 20)) == ("scheduled", "10:20")
    await new_session(engine, trigger="10:20")
    assert await r._due(seat, _at(14, 36)) is None and seat.waiting


async def test_filings_are_read_once_before_each_session(
    engine: AsyncEngine, monkeypatch: pytest.MonkeyPatch
) -> None:
    r = Runner(engine, _settings())
    r._sec = object()  # type: ignore[assignment]
    read: list[date] = []

    async def near(_e: Any, _s: Any, *, today: date, task: str) -> int:
        assert task == FILINGS_AGAIN
        read.append(today)
        raise RuntimeError("no answer")  # which costs neither the tick nor the session

    monkeypatch.setattr(runner, "read_near_filings", near)
    monkeypatch.setattr(r._alerts, "notify", AsyncMock())
    for hour, minute in ((9, 40), (10, 6), (10, 19), (10, 20), (12, 0), (14, 36), (14, 40)):
        r._maybe_read_filings(_at(hour, minute))
        if r._filings:
            await r._filings
    assert len(read) == 2


async def test_the_page_a_session_was_sent_is_kept(engine: AsyncEngine, tmp_path: Any) -> None:
    await market(engine)
    settings = _settings()
    settings.data_dir = tmp_path
    llm = FakeClaude([calls("finish", summary="S")])
    seat = Seat(desk(engine, FakeAlpaca()), llm, "who you are", "p", None)  # type: ignore[arg-type]

    async def panels() -> Any:
        return panel(days=300)

    row = await runner.sit(
        engine,
        seat,
        panels,  # type: ignore[arg-type]
        settings,
        kind="scheduled",
        trigger="10:20",
    )
    [path] = (tmp_path / "prompts" / "agent").rglob("*.gz")
    assert row.status == "done" and path.name == f"session-{row.id}-agent.txt.gz"
    sent = llm.seen[0][0]["content"]
    assert kept.read(path) == f"=== system ===\nwho you are\n\n=== page ===\n{sent}\n"


async def test_the_scoreboard_compares_the_same_days(engine: AsyncEngine) -> None:
    day = today_eastern()
    async with engine.begin() as conn:
        for account, start, ends in (("agent", 100, (110, 99)), ("agent-twin", 100, (101, 102))):
            for k, end in enumerate(ends):
                await conn.execute(
                    text(
                        "INSERT INTO daily_pnl (account, date, starting_equity, ending_equity, "
                        "realized_pnl, return_pct, trades_count) VALUES (:a, :d, :s, :e, 0, 0, 0)"
                    ),
                    {
                        "a": account,
                        "d": (day - timedelta(days=2 - k)).isoformat(),
                        "s": start,
                        "e": end,
                    },
                )
        for k, close in ((4, 50), (3, 100), (2, 104), (1, 105)):
            await conn.execute(
                text(
                    "INSERT INTO daily_bars (symbol, day, adjustment, open, high, low, close, "
                    "volume, fetched_at) VALUES ('SPUS', :d, 'all', 1, 1, 1, :c, 1, now())"
                ),
                {"d": day - timedelta(days=k), "c": close},
            )
    got = await score(engine)
    lines = {x.name: x for x in got.lines}
    assert (lines["agent"].return_pct, lines["agent"].worst_fall_pct) == (-1.0, -10.0)
    assert lines["agent-twin"].return_pct == 2.0
    assert lines["SPUS"].return_pct == 5.0  # from the close before the first day
    assert not got.enough_days and got.pairs is None


def test_every_agent_is_set_against_its_own_twin_over_the_days_all_have() -> None:
    first, second = date(2026, 12, 17), date(2026, 12, 18)
    books = {
        "agent": {first: (100.0, 150.0), second: (150.0, 153.0)},  # the first day is its alone
        "agent-twin": {first: (100.0, 100.0), second: (100.0, 101.0)},
        "agent-2": {second: (100.0, 99.0)},
        "agent-twin-2": {second: (100.0, 100.0)},
    }
    got = compare(books)
    assert got is not None and (got.since, got.days) == (second, 1)
    assert (got.gaps, got.mean, got.ahead) == ([1.0, -1.0], 0.0, 1)


async def test_the_copies_open_with_the_agents_first_money_and_only_agents_have_tools(
    engine: AsyncEngine,
) -> None:
    r = Runner(engine, _settings())
    r._agent = _seat(r, engine)
    await r._seat_the_simulated()
    assert [s.book for s in r._seats] == list(AGENT_BOOKS) and len(r._seats) == 10
    for with_tools, without in AGENT_PAIRS[1:]:
        seats = {s.book: s for s in r._seats}
        assert seats[with_tools].look is not None and seats[without].look is None
        assert (await seats[with_tools].desk.broker.get_account_info()).equity == 100_000


async def test_copies_wait_for_a_place_and_leave_the_first_pair_its_money(
    engine: AsyncEngine,
) -> None:
    r = Runner(engine, _settings())
    assert await r._copies_may_sit()
    async with engine.begin() as conn:
        await conn.execute(
            text(
                "INSERT INTO llm_spend (day, consumer, calls, spent_usd) "
                "VALUES ((now() AT TIME ZONE 'utc')::date, 'agent', 1, 64)"
            )
        )
    assert not await r._copies_may_sit()
    await r._meter.check()  # the first pair still sits


async def test_one_pass_asks_for_the_same_prices_once() -> None:
    source = AsyncMock(return_value={"AAA": 1})
    quotes = Quotes(source)
    assert await quotes("AAA") == await quotes("AAA") == {"AAA": 1}
    await quotes("AAA,BBB")
    assert source.await_count == 2
