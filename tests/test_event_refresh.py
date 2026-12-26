"""The evening event refresh: every step runs, a failing one is reported, not fatal."""

from __future__ import annotations

import logging
from datetime import UTC, date, datetime
from types import SimpleNamespace

import pytest
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncEngine

import halal_trader.events.earnings_parse as ep
from halal_trader.events import daily, history
from halal_trader.market_hours import MARKET_TZ


async def three(*a, **k):
    return 3


_REFRESH = daily.refresh_filings


async def _all_read(engine, _sec, companies, **_k):
    for cik in companies:
        await daily._mark(engine, daily.FILINGS_OF, str(cik), 3)
    return 3


def _stub_steps(monkeypatch: pytest.MonkeyPatch) -> SimpleNamespace:
    """Every step but news and facts returns 3; news fails. Returns the settings."""

    async def companies(*_a, **_k):
        return {1: "AAA"}

    async def symbols(_engine):
        return {"AAA"}

    async def near(*_a, **_k):
        return {2: "NEAR"}

    async def boom(*a, **k):
        raise RuntimeError("alpaca down")

    monkeypatch.setattr(history, "covered_companies", companies)
    monkeypatch.setattr(history, "covered_symbols", symbols)
    monkeypatch.setattr(history, "backfill_news", boom)
    monkeypatch.setattr(daily, "refresh_filings", _all_read)
    monkeypatch.setattr(daily, "near_companies", near)
    monkeypatch.setattr(history, "backfill_eps", three)
    monkeypatch.setattr(history, "backfill_insiders", three)
    import halal_trader.events.llm_score as ls

    monkeypatch.setattr(ls, "score_all", three)
    monkeypatch.setattr("halal_trader.core.llm.create_classifier_llm", lambda s: object())
    return SimpleNamespace(
        edgar=SimpleNamespace(user_agent="t t@example.invalid"),
        alpaca=SimpleNamespace(api_key="k", secret_key="s", paper_trade=True),
        llm=SimpleNamespace(classifier_model="m", monthly_live_usd=25.0, monthly_research_usd=15.0),
        glm=None,
    )


async def test_each_step_reports_and_the_rest_still_run(
    engine: AsyncEngine, monkeypatch: pytest.MonkeyPatch
) -> None:
    settings = _stub_steps(monkeypatch)
    monkeypatch.setattr(ep, "extract_all", three)
    run = await daily.refresh_events(engine, settings, today=date(2026, 10, 2))

    assert run.counts == {
        "news_symbols": 0,
        "filings": 3,
        "filings_all": 3,
        "eps": 3,
        "insiders": 3,
        "facts": 3,
        "llm_scores": 3,
    }
    assert len(run.errors) == 1 and "alpaca down" in run.errors[0]
    # The names acted on are read every evening, all the others weekly: on the seventh
    # evening, though each mark is made on the next day by the clock in UTC.
    read = []
    async with engine.begin() as conn:
        await conn.execute(
            text(
                "UPDATE backfill_progress SET done_at = :t WHERE task = 'filings-of' AND unit = '1'"
            ),
            {"t": datetime(2026, 10, 3, 0, 37, tzinfo=UTC)},
        )
    for day in range(3, 10):
        again = await daily.refresh_events(engine, settings, today=date(2026, 10, day))
        assert again.counts["filings"] == 3
        read.append(again.counts["filings_all"])
    assert read == [0, 0, 0, 0, 0, 0, 3]
    at = await daily.filings_read(engine)
    assert at is not None and at == await daily.filings_read(engine, evening_only=True)


async def _seed_superseded(engine: AsyncEngine) -> None:
    """One earnings headline, read by v3 and by a pin-less v4 parser."""
    from halal_trader.events.store import EventRecord, EventRecorder

    t = datetime(2026, 10, 1, 20, tzinfo=UTC)
    headline = "Micron Technology Q4 Adj. EPS $33.42 Beats $31.45 Estimate"
    await EventRecorder(engine).record(
        [EventRecord("alpaca", "1", "news", "MU", t, t, {"headline": headline})]
    )
    async with engine.begin() as conn:
        for label in (ep.EXTRACTOR_V3, ep.EXTRACTOR_V4):
            await conn.execute(
                text(
                    "INSERT INTO event_facts (event_id, extractor, kind, fields) "
                    "SELECT id, :x, 'none', '{}'::jsonb FROM events"
                ),
                {"x": label},
            )


async def _labels(engine: AsyncEngine) -> dict[str, int]:
    async with engine.connect() as conn:
        rows = await conn.execute(
            text("SELECT extractor, count(*) AS n FROM event_facts GROUP BY 1")
        )
        return {r.extractor: r.n for r in rows}


async def test_the_facts_step_reads_every_event_then_drops_the_superseded_facts(
    engine: AsyncEngine, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    settings = _stub_steps(monkeypatch)
    await _seed_superseded(engine)
    with caplog.at_level(logging.INFO, logger=daily.__name__):
        run = await daily.refresh_events(engine, settings, today=date(2026, 10, 2))

    assert run.counts["facts"] == 1
    assert await _labels(engine) == {ep.EXTRACTOR_V3: 1, ep.EXTRACTOR: 1}
    # The deletion is logged with its count, never silent.
    assert "deleted 1 superseded fact row(s)" in caplog.text


async def test_a_run_keeping_superseded_facts_reads_every_event_and_deletes_none(
    engine: AsyncEngine, monkeypatch: pytest.MonkeyPatch
) -> None:
    settings = _stub_steps(monkeypatch)
    await _seed_superseded(engine)
    with daily.keeping_superseded():
        run = await daily.refresh_events(engine, settings, today=date(2026, 10, 2))

    assert run.counts["facts"] == 1
    # This parser's facts are added; every other label's stay (a hand run).
    assert await _labels(engine) == {ep.EXTRACTOR_V3: 1, ep.EXTRACTOR_V4: 1, ep.EXTRACTOR: 1}
    # Outside the block the evening run drops them again.
    await daily.refresh_events(engine, settings, today=date(2026, 10, 2))
    assert await _labels(engine) == {ep.EXTRACTOR_V3: 1, ep.EXTRACTOR: 1}


async def test_a_failed_extraction_deletes_no_facts(
    engine: AsyncEngine, monkeypatch: pytest.MonkeyPatch
) -> None:
    settings = _stub_steps(monkeypatch)
    await _seed_superseded(engine)

    async def interrupted(*a, **k):
        raise RuntimeError("connection lost")

    monkeypatch.setattr(ep, "extract_all", interrupted)
    run = await daily.refresh_events(engine, settings, today=date(2026, 10, 2))

    assert "facts" not in run.counts
    assert any("events facts" in e and "connection lost" in e for e in run.errors)
    # Not every event is read under the current label: the old facts stay.
    assert await _labels(engine) == {ep.EXTRACTOR_V3: 1, ep.EXTRACTOR_V4: 1}


async def _screen(engine: AsyncEngine, as_of: date, *rows: tuple[str, int, str]) -> None:
    async with engine.begin() as conn:
        await conn.execute(
            text(
                "INSERT INTO halal_screen_results (as_of, symbol, cik, sic_description, verdict, "
                "reasons, metrics, method, screened_at) "
                "VALUES (:a, :s, :c, '', :v, '[]', '{}', 't', now())"
            ),
            [{"a": as_of, "s": s, "c": c, "v": v} for s, c, v in rows],
        )


async def test_what_is_halal_held_or_watched_is_read_every_evening(engine: AsyncEngine) -> None:
    from halal_trader.events.history import covered_companies

    today = date(2026, 12, 28)
    await _screen(engine, date(2026, 6, 26), ("LEFT", 5, "halal"), ("NEVER", 6, "not_halal"))
    await _screen(
        engine,
        date(2026, 12, 23),
        ("GOOG", 1, "halal"),
        ("GOOGL", 1, "halal"),
        ("HELD", 2, "not_halal"),
        ("WATCH", 3, "not_halal"),
        ("OTHER", 4, "not_halal"),
    )
    async with engine.begin() as conn:
        await conn.execute(
            text(
                "INSERT INTO agent_positions (book, symbol, opened_at, quantity, entry_price, "
                "initial_stop, stop_loss, review_on, thesis, invalidation, high_water, "
                "screen_as_of) VALUES ('agent-3', 'HELD', now(), 1, 1, 1, 1, :d, '', '', 1, :d)"
            ),
            {"d": today},
        )
        await conn.execute(
            text(
                "INSERT INTO agent_watches (book, created_at, symbol, kind, due, note) "
                "VALUES ('agent', now(), 'WATCH', 'filing', :d, '')"
            ),
            {"d": today},
        )
    near = await daily.near_companies(engine, await covered_companies(engine), today=today)
    assert near == {1: "GOOG", 2: "HELD", 3: "WATCH"}


class _Edgar:
    def __init__(self, *down: int) -> None:
        self.down = down
        self.asked: list[int] = []

    async def submissions(self, cik: int):
        from halal_trader.compliance.sec import SecUnavailable

        self.asked.append(cik)
        if cik in self.down:
            raise SecUnavailable("no answer")
        return {
            "filings": {
                "recent": {
                    "form": ["8-K"],
                    "filingDate": ["2026-12-17"],
                    "acceptanceDateTime": ["2026-12-17T13:32:00.000Z"],
                    "accessionNumber": [f"{cik:010d}-26-000001"],
                    "items": ["2.02,9.01"],
                }
            }
        }

    async def acceptance(self, cik: int, accession: str):
        return datetime(2026, 12, 17, 13, 32, tzinfo=UTC)


async def test_one_company_edgar_does_not_answer_for_costs_no_other_its_filings(
    engine: AsyncEngine,
) -> None:
    today = date(2026, 12, 17)
    await _screen(engine, today, *((f"S{n:02d}", n, "halal") for n in range(1, 31)))
    with pytest.raises(RuntimeError, match=r"not read for 1 of 30: S02$"):
        await daily.read_near_filings(engine, _Edgar(2), today=today, task=daily.FILINGS_NEAR)
    async with engine.connect() as conn:
        got = set((await conn.execute(text("SELECT symbol FROM events"))).scalars())
    assert got == {f"S{n:02d}" for n in range(1, 31)} - {"S02"}
    assert await daily.filings_read(engine) is not None  # nearly everything was read
    assert (await daily.read_times(engine)).keys() == set(range(1, 31)) - {2}


async def test_an_edgar_that_stops_answering_is_left_alone_and_the_reading_not_counted(
    engine: AsyncEngine, monkeypatch: pytest.MonkeyPatch
) -> None:
    """It answered for the first company only: all 300 were asked, at half a minute of
    retries each, and the page then said that nobody had filed."""
    today = date(2026, 12, 17)
    await _screen(engine, today, *((f"S{n:03d}", n, "halal") for n in range(1, 301)))
    down = _Edgar(*range(2, 301))
    with pytest.raises(RuntimeError, match=r"not read for 299 of 300: S002"):
        await daily.read_near_filings(engine, down, today=today, task=daily.FILINGS_NEAR)
    assert down.asked == [1, 2, 3, 4, 5, 6]
    assert await daily.filings_read(engine) is None
    assert (await daily.read_times(engine)).keys() == {1}

    # An answer now and then starts the count again, but not the time lost.
    now = 0.0

    def ticking() -> float:
        nonlocal now
        now += 60.0  # each failure takes a minute here
        return now

    monkeypatch.setattr(daily.clock, "monotonic", ticking)
    now_and_then = _Edgar(*(n for n in range(1, 301) if n % 3))
    unread: list[str] = []
    companies = {n: f"S{n:03d}" for n in range(1, 301)}
    await daily.refresh_filings(engine, now_and_then, companies, unread=unread)
    assert len([n for n in now_and_then.asked if n % 3]) == 11
    assert len(unread) == 300 - 5


async def test_companies_the_weekly_reading_missed_are_asked_for_the_next_evening(
    engine: AsyncEngine, monkeypatch: pytest.MonkeyPatch
) -> None:
    import halal_trader.compliance.sec as sec

    settings = _stub_steps(monkeypatch)
    monkeypatch.setattr(daily, "refresh_filings", _REFRESH)
    monkeypatch.setattr(ep, "extract_all", three)

    async def companies(*_a, **_k):
        return {n: f"S{n:02d}" for n in range(1, 31)}

    async def nobody(*_a, **_k):
        return {}

    monkeypatch.setattr(history, "covered_companies", companies)
    monkeypatch.setattr(daily, "near_companies", nobody)
    evenings = []
    for edgar in (_Edgar(*range(3, 31)), _Edgar(), _Edgar()):

        async def aclose() -> None: ...

        edgar.aclose = aclose  # type: ignore[attr-defined]
        monkeypatch.setattr(sec, "SecClient", lambda _ua, e=edgar: e)
        run = await daily.refresh_events(engine, settings, today=datetime.now(MARKET_TZ).date())
        evenings.append((edgar.asked, [e for e in run.errors if "filings_all" in e]))
    (first, said), (second, quiet), (third, _) = evenings
    assert first == [1, 2, 3, 4, 5, 6, 7] and "not read for 28 of 30" in said[0]
    assert second == list(range(3, 31)) and quiet == [] and third == []


async def test_earnings_are_read_again_until_they_are_newer_than_the_report(
    engine: AsyncEngine,
) -> None:
    """Not only for reports of the last week: one stored late was never read."""
    from halal_trader.events.store import EventRecord, EventRecorder

    def ny(day: int) -> datetime:
        return datetime(2026, 12, day, 21, tzinfo=UTC)

    await EventRecorder(engine).record(
        [EventRecord("sec", s, "10-q", s, ny(1), ny(1), {}) for s in ("OLD", "SOON", "DONE")]
    )
    async with engine.begin() as conn:
        for cik, at in ((1, datetime(2026, 11, 1, tzinfo=UTC)), (2, ny(2)), (3, ny(4))):
            await conn.execute(
                text(
                    "INSERT INTO backfill_progress (task, unit, items, done_at) "
                    "VALUES ('eps', :u, 1, :a)"
                ),
                {"u": str(cik), "a": at},
            )
    companies = {1: "OLD", 2: "SOON", 3: "DONE", 4: "NEVER"}
    assert await daily.unread_earnings(engine, companies) == {1: "OLD", 2: "SOON"}


async def test_a_reader_gone_silent_is_reported_and_a_closed_one_is_not(
    engine: AsyncEngine, monkeypatch: pytest.MonkeyPatch
) -> None:
    from halal_trader.events.store import EventRecord, EventRecorder

    today, at = date(2026, 12, 18), datetime(2026, 12, 16, 21, tzinfo=UTC)
    results = {"items": ["2.02"]}
    await EventRecorder(engine).record(
        [EventRecord("sec", f"a{n}", "8-k", f"S{n}", at, at, results) for n in range(20)]
        + [EventRecord("alpaca", f"n{n}", "news", f"S{n}", at, at, {}) for n in range(20)]
    )
    assert await daily.silent_results(engine, today=today) is None  # closed, and said to be
    monkeypatch.setattr(ep, "RESULTS_END", None)
    assert "20 results were filed" in str(await daily.silent_results(engine, today=today))
    async with engine.begin() as conn:
        await conn.execute(
            text(
                "INSERT INTO event_facts (event_id, extractor, kind, fields) "
                "SELECT id, :x, 'result', '{}' FROM events WHERE kind = 'news'"
            ),
            {"x": ep.EXTRACTOR},
        )
    assert await daily.silent_results(engine, today=today) is None
    monkeypatch.setattr(ep, "RESULTS_END", date(2026, 11, 13))
    assert "can be reopened" in str(await daily.silent_results(engine, today=today))


async def test_headlines_stored_without_their_symbols_are_filled_once(engine: AsyncEngine) -> None:
    from halal_trader.data.alpaca_market import NewsArticle
    from halal_trader.events.store import EventRecord, EventRecorder

    at = datetime(2026, 12, 3, 15, tzinfo=UTC)
    await _screen(engine, date(2026, 12, 1), ("NVDA", 1, "halal"))
    live = {"headline": "live", "observe_only": True}
    await EventRecorder(engine).record(
        [
            EventRecord("alpaca", "alpaca:1", "news", "NVDA", at, at, live),
            EventRecord("alpaca", "alpaca:2", "news", "NVDA", at, at, live),  # gone from the feed
        ]
    )
    asked = []

    class Market:
        async def news(self, _symbols, *, start, **_k):
            asked.append(start.date())
            return [NewsArticle(1, "again", "", "", "fiscal.ai", ("NVDA", "AMD"), at)]

    days = {"start": date(2026, 12, 1), "end": date(2026, 12, 20)}
    assert await daily.fill_symbols(engine, Market(), **days) == 1
    assert await daily.fill_symbols(engine, Market(), **days) == 0
    assert asked == [date(2026, 12, 3)]
    async with engine.connect() as conn:
        rows = await conn.execute(text("SELECT payload FROM events ORDER BY source_id"))
        first, second = rows.scalars()
    assert first == live | {"symbols": ["NVDA", "AMD"]} and second == live
