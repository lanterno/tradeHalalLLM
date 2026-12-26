"""Keeping the event store current, each evening (called by research/daily.py).

The backfills fill history once; this tops it up so the forward record --
the only evidence a strategy cannot have been fitted to -- has no gaps:

* news of the last week (finished days are skipped, so normally one day);
* the **recent** SEC filings of every halal, held and watched company each
  evening, and of every other covered company weekly (older pages never
  change), each new one stamped from its EDGAR header. The agent's process
  reads the first group again before each session (:func:`read_near_filings`).
  Each company's reading is marked by itself: one EDGAR did not answer for is
  asked for again the next evening, and a page can say it is not known;
* EPS facts again for companies whose newest 10-Q or 10-K is later than their
  last reading;
* any insider-transaction quarter SEC has published since the last run;
* earnings facts from the new headlines (every headline again after a
  parser change, then the superseded parser's facts are deleted, except in
  a block of :func:`keeping_superseded`), and LLM scores for new company
  headlines (research budget pool; stops at its cap). No earnings fact has
  come since ``earnings_parse.RESULTS_END``: see :func:`silent_results`.

Each step reports its own error; none blocks the others.
"""

from __future__ import annotations

import logging
import time as clock
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from datetime import UTC, date, datetime, time, timedelta
from typing import Any, Final

from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncEngine

from halal_trader.market_hours import MARKET_TZ

logger = logging.getLogger(__name__)

FILINGS_EVERY = timedelta(days=7)  # the companies outside near_companies
# backfill_progress tasks. One mark a company, its unit the CIK: when EDGAR last gave its
# filings. The other two are readings of all the near companies, their unit the day.
FILINGS_OF: Final = "filings-of"
FILINGS_NEAR: Final = "filings-near"  # each evening
FILINGS_AGAIN: Final = "filings-near-again"  # before an agent session
# Off the screen this recently still counts as near: a name that failed a week
# ago may be held, or pass again.
NEAR_FOR: Final = timedelta(days=45)
# XBRL facts can reach the API a day or two after the filing they came in.
EPS_LAG: Final = timedelta(days=2)
RESULTS_FILED_MIN: Final = 20  # results filed (or read) in a week that make silence a fault
# The reactor stored its headlines without the article's symbols until this
# repair; from here on they are filled in, so the nightly scorer reads them.
SYMBOLS_FROM: Final = date(2026, 12, 1)
SYMBOLS_TASK: Final = "news-symbols"
# EDGAR header requests per filings refresh (about 0.4 s each: 7 minutes at
# most). A week brings 320 new filings at the median, 1,040 at the 90th
# percentile and up to 1,600 (2023-2026). Replayed week by week over those
# years, 1,000 a run and the catch-up leave no filing unchecked; 500 left
# 15% at the JSON time for good, earnings 8-Ks among them, because an
# earnings week's overflow was older than CATCH_UP before a run had
# requests to spare.
HEADER_BUDGET = 1000
# When EDGAR is not answering, each company costs half a minute of retries or more. A
# reading stops after this many in a row, or this long lost in all, whatever it has stored.
GIVE_UP_AFTER = 5
LOST_AT_MOST: Final = timedelta(minutes=10)
UNREAD_AT_MOST: Final = 0.05  # of the near companies, for the reading to count as made
CATCH_UP = timedelta(days=30)  # what a run's spare requests correct
# Whether the facts step deletes the superseded parsers' facts. The bot's
# evening run does: it runs the fleet's parser. A hand run keeps them unless
# asked (`books run --drop-superseded`): from any other checkout the drop
# deletes the facts the bot reads. Context-local, like the LLM meter.
_drop_superseded: ContextVar[bool] = ContextVar("events_drop_superseded", default=True)


@contextmanager
def keeping_superseded() -> Iterator[None]:
    """Run every facts step inside this block (and its tasks) without deleting
    the superseded parsers' facts."""
    token = _drop_superseded.set(False)
    try:
        yield
    finally:
        _drop_superseded.reset(token)


@dataclass
class EventRefresh:
    counts: dict[str, int] = field(default_factory=dict)
    errors: list[str] = field(default_factory=list)


async def filings_read(engine: AsyncEngine, *, evening_only: bool = False) -> datetime | None:
    """When nearly all the halal, held and watched names were last read at EDGAR (UTC).
    A reading that was mostly refused does not count; :func:`read_times` has each company."""
    tasks = [FILINGS_NEAR] + ([] if evening_only else [FILINGS_AGAIN])
    async with engine.connect() as conn:
        value: datetime | None = (
            await conn.execute(
                text("SELECT max(done_at) FROM backfill_progress WHERE task = ANY(:t)"),
                {"t": tasks},
            )
        ).scalar()
    return value


async def read_times(engine: AsyncEngine) -> dict[int, datetime]:
    """CIK -> when EDGAR last gave that company's filings (UTC)."""
    async with engine.connect() as conn:
        rows = await conn.execute(
            text("SELECT unit, done_at FROM backfill_progress WHERE task = :t"), {"t": FILINGS_OF}
        )
        return {int(r.unit): r.done_at for r in rows}


async def _mark(engine: AsyncEngine, task: str, unit: str, items: int) -> None:
    from halal_trader.events.history import _mark as mark

    await mark(engine, task, unit, items)


async def refresh_filings(
    engine: AsyncEngine,
    sec: Any,
    companies: dict[int, str],
    *,
    header_budget: int = HEADER_BUDGET,
    today: date | None = None,
    unread: list[str] | None = None,
) -> int:
    """Store the covered companies' recent filings that are new to the store.

    Each new filing is stamped at its EDGAR header's acceptance time before
    it is stored (the submissions JSON's is hours late for a third of them):
    one request per filing, at most ``header_budget`` per run, each company's
    structural and earnings 8-Ks first. The header's time then goes to every
    row of the filing, under the other symbols it was stored under before
    too, and its unit is marked in ``filing-times``. A filing stored before
    under another symbol and stamped from its header takes that time with
    no request. Past the budget, or when the header is missing or EDGAR
    stops answering, a filing keeps the JSON's time, marked
    ``time_source: json``. With ``today``, what is left of the budget
    corrects the stored filings of the last ``CATCH_UP`` that no pass has
    checked: those, and what another path stored with the JSON's time.

    Each company read is marked under ``FILINGS_OF``. One EDGAR does not
    answer for stops the refresh, unless ``unread`` is given: then its symbol
    is added there and the rest are still read, until ``GIVE_UP_AFTER`` in a
    row or ``LOST_AT_MOST`` spent on such answers. From there on nobody is
    asked, and all the companies left are added to ``unread``.
    """
    import httpx

    from halal_trader.compliance.sec import SecUnavailable
    from halal_trader.events import history
    from halal_trader.events.store import EventRecord, EventRecorder

    # EDGAR down, or refusing (a 403 when over its rate): the filings are
    # still stored, with the JSON's time.
    edgar_failed = (SecUnavailable, httpx.HTTPError)
    recorder = EventRecorder(engine, raise_errors=True)
    budget = header_budget
    written = 0
    in_a_row, lost = 0, 0.0
    for cik, symbol in sorted(companies.items()):
        if unread is not None and (
            in_a_row >= GIVE_UP_AFTER or lost > LOST_AT_MOST.total_seconds()
        ):
            unread.append(symbol)
            continue
        asked = clock.monotonic()
        try:
            subs = await sec.submissions(cik)
        except edgar_failed as exc:
            if unread is None:
                raise
            logger.warning("%s's filings could not be read: %r", symbol, exc)
            unread.append(symbol)
            in_a_row += 1
            lost += clock.monotonic() - asked
            continue
        in_a_row = 0
        if not subs:
            continue
        fresh = await history.unstored_filings(
            engine, history.filing_records(subs["filings"]["recent"], symbol)
        )
        fresh.sort(key=lambda r: history.filing_priority(r.kind, r.payload.get("items") or []))
        known = await history.header_times(engine, [r.source_id for r in fresh])
        stamped: list[EventRecord] = []
        fixes: dict[str, tuple[datetime, int]] = {}
        for record in fresh:
            accepted = known.get(record.source_id)
            if accepted is None and budget > 0:
                budget -= 1
                try:
                    accepted = await sec.acceptance(cik, record.source_id)
                except edgar_failed as exc:
                    logger.warning("filing headers unavailable, using the JSON times: %r", exc)
                    budget = 0
                if accepted is not None:
                    delta = history.time_delta(record.published_at, accepted)
                    fixes[record.source_id] = (accepted, delta)
            stamped.append(history.header_stamped(record, accepted))
        written += await recorder.record(stamped)
        await history.write_times(engine, fixes)
        await _mark(engine, FILINGS_OF, str(cik), len(stamped))
    if today is not None and budget > 0 and in_a_row < GIVE_UP_AFTER:
        try:
            await history.correct_filing_times(
                engine,
                sec,
                start=today - CATCH_UP,
                end=today,
                forms=sorted(history.FILING_FORMS),
                limit=budget,
            )
        except edgar_failed as exc:
            logger.warning("filing-time catch-up stopped: %r", exc)
    return written


async def near_companies(
    engine: AsyncEngine, companies: dict[int, str], *, today: date
) -> dict[int, str]:
    """The companies something here may act on: halal on a screen of the last ``NEAR_FOR``,
    held or lately traded by any account, or watched by the agent. Matched by CIK, so a
    second share class (GOOGL) brings its company (stored as GOOG)."""
    since = today - NEAR_FOR
    async with engine.connect() as conn:
        rows = await conn.execute(
            text(
                "WITH near AS ("
                "SELECT symbol FROM halal_screen_current WHERE verdict = 'halal' AND as_of >= :d "
                "UNION SELECT symbol FROM agent_positions WHERE closed_at IS NULL "
                "UNION SELECT symbol FROM agent_watches WHERE ended_at IS NULL "
                "UNION SELECT symbol FROM core_orders WHERE submitted_at >= :t "
                "UNION SELECT symbol FROM trades WHERE timestamp >= :t) "
                "SELECT DISTINCT cik FROM halal_screen_current "
                "WHERE cik IS NOT NULL AND symbol IN (SELECT symbol FROM near)"
            ),
            {"d": since, "t": datetime.combine(since, time(), MARKET_TZ)},
        )
        return {int(r.cik): companies[int(r.cik)] for r in rows if int(r.cik) in companies}


async def read_near_filings(engine: AsyncEngine, sec: Any, *, today: date, task: str) -> int:
    """Store what the near companies filed since the last reading, and mark the reading
    if nearly all of them were read.

    Companies that could not be read are named in the error raised after the others
    are stored."""
    from halal_trader.events.history import covered_companies

    near = await near_companies(engine, await covered_companies(engine), today=today)
    unread: list[str] = []
    n = await refresh_filings(engine, sec, near, today=today, unread=unread)
    if len(unread) <= UNREAD_AT_MOST * len(near):
        await _mark(engine, task, today.isoformat(), n)
    if unread:
        raise RuntimeError(_not_read(unread, near))
    return n


def _not_read(unread: list[str], asked: dict[int, str]) -> str:
    more = ", ..." if len(unread) > 12 else ""
    return f"filings not read for {len(unread)} of {len(asked)}: {', '.join(unread[:12])}{more}"


async def due_companies(
    engine: AsyncEngine, companies: dict[int, str], *, today: date
) -> dict[int, str]:
    """The companies whose filings were last read ``FILINGS_EVERY`` ago or longer, by New
    York's day: in UTC an evening's mark is a day ahead, and a week took eight."""
    read = await read_times(engine)
    return {
        cik: symbol
        for cik, symbol in companies.items()
        if (at := read.get(cik)) is None or today - at.astimezone(MARKET_TZ).date() >= FILINGS_EVERY
    }


async def unread_earnings(engine: AsyncEngine, companies: dict[int, str]) -> dict[int, str]:
    """Companies whose newest 10-Q or 10-K came after their EPS was last read, with
    ``EPS_LAG`` for the figures to appear. Not "the last week's": a report that was
    stored late, or read too soon, left a company on its old quarter for good."""
    async with engine.connect() as conn:
        reported = {
            r.symbol: r.at
            for r in await conn.execute(
                text(
                    "SELECT symbol, max(published_at) AS at FROM events "
                    "WHERE kind IN ('10-q', '10-k') GROUP BY symbol"
                )
            )
        }
        read = {
            r.unit: r.done_at
            for r in await conn.execute(
                text("SELECT unit, done_at FROM backfill_progress WHERE task = 'eps'")
            )
        }
    return {
        cik: symbol
        for cik, symbol in companies.items()
        if (at := reported.get(symbol)) is not None
        and ((done := read.get(str(cik))) is None or at > done - EPS_LAG)
    }


async def fill_symbols(engine: AsyncEngine, market: Any, *, start: date, end: date) -> int:
    """Give headlines the reactor stored without their article's symbols the list they lack,
    by asking for those days once more (EventRecorder adds it and changes nothing else).
    Each day is asked for once; returns the rows filled."""
    from halal_trader.events import history

    lacking = text(
        "SELECT (published_at AT TIME ZONE 'UTC')::date AS d, count(*) AS n FROM events "
        "WHERE kind = 'news' AND source = 'alpaca' AND published_at >= :t "
        "AND NOT payload ? 'symbols' GROUP BY 1 ORDER BY 1"
    )
    at = {"t": datetime.combine(start, time(), UTC)}
    async with engine.connect() as conn:
        before = {r.d: r.n for r in await conn.execute(lacking, at)}
    done = await history._done(engine, SYMBOLS_TASK)
    covered = await history.covered_symbols(engine)
    filled = 0
    for day in (d for d in before if d <= end and d.isoformat() not in done):
        await history.store_news_day(engine, market, day, covered)
        async with engine.connect() as conn:
            left = {r.d: r.n for r in await conn.execute(lacking, at)}.get(day, 0)
        await _mark(engine, SYMBOLS_TASK, day.isoformat(), before[day] - left)
        filled += before[day] - left
    return filled


async def silent_results(engine: AsyncEngine, *, today: date) -> str | None:
    """Why the headline reader's silence is a fault, or None when it is expected.

    A week in which companies filed results and no headline gave one means the patterns no
    longer fit the feed, not that nobody reported. It has been so since ``RESULTS_END``, which
    is written down; the opposite is reported too: facts again after a series was closed."""
    from halal_trader.events.earnings_parse import EXTRACTOR, RESULTS_END

    week = datetime.combine(today - timedelta(days=7), time(), MARKET_TZ)
    async with engine.connect() as conn:
        filed, read = (
            await conn.execute(
                text(
                    "SELECT (SELECT count(*) FROM events WHERE kind = '8-k' "
                    "AND published_at >= :t AND payload->'items' ? '2.02'), "
                    "(SELECT count(*) FROM events e JOIN event_facts f ON f.event_id = e.id "
                    "WHERE e.kind = 'news' AND e.published_at >= :t AND f.extractor = :x "
                    "AND f.kind = 'result')"
                ),
                {"t": week, "x": EXTRACTOR},
            )
        ).one()
    if RESULTS_END is None:
        if filed >= RESULTS_FILED_MIN and not read:
            return f"{filed} results were filed in a week and no headline gave one"
    elif read >= RESULTS_FILED_MIN:
        return (
            f"headlines give results again ({read} in a week): "
            f"the series closed on {RESULTS_END} can be reopened"
        )
    return None


async def refresh_events(engine: AsyncEngine, settings: Any, *, today: date) -> EventRefresh:
    from halal_trader.compliance.sec import SecClient
    from halal_trader.data.alpaca_market import AlpacaMarketData
    from halal_trader.events import history

    run = EventRefresh()
    sec = SecClient(settings.edgar.user_agent)
    try:
        companies = await history.covered_companies(engine)
        steps: list[tuple[str, Any]] = []

        async def news() -> int:
            market = AlpacaMarketData.from_settings(settings)
            try:
                return await history.backfill_news(
                    engine,
                    market,
                    symbols=await history.covered_symbols(engine),
                    start=today - timedelta(days=7),
                )
            finally:
                await market.aclose()

        async def news_symbols() -> int:
            market = AlpacaMarketData.from_settings(settings)
            try:
                return await fill_symbols(
                    engine, market, start=SYMBOLS_FROM, end=today - timedelta(days=1)
                )
            finally:
                await market.aclose()

        async def filings() -> int:
            return await read_near_filings(engine, sec, today=today, task=FILINGS_NEAR)

        async def filings_all() -> int:
            if not (due := await due_companies(engine, companies, today=today)):
                return 0
            unread: list[str] = []
            n = await refresh_filings(engine, sec, due, today=today, unread=unread)
            if unread:
                raise RuntimeError(_not_read(unread, due))
            return n

        async def eps() -> int:
            reporters = await unread_earnings(engine, companies)
            async with engine.begin() as conn:  # let backfill_eps re-read them
                await conn.execute(
                    text("DELETE FROM backfill_progress WHERE task = 'eps' AND unit = ANY(:u)"),
                    {"u": [str(c) for c in reporters]},
                )
            return await history.backfill_eps(engine, sec, reporters)

        async def insiders() -> int:
            return await history.backfill_insiders(
                engine, sec, companies, start=today - timedelta(days=400)
            )

        async def facts() -> int:
            from halal_trader.events.earnings_parse import drop_superseded, extract_all

            # The readers select only EXTRACTOR's facts: from a parser deploy
            # until extract_all returns they see none, whatever the order here.
            # Extracting first keeps the older labels' facts when it fails (its
            # error skips the drop), for a rollback to read.
            stored = await extract_all(engine)
            if fault := await silent_results(engine, today=today):
                run.errors.append(f"events facts: {fault}")
            if not _drop_superseded.get():
                logger.info("event refresh facts: the superseded parsers' facts are kept")
                return stored
            dropped = await drop_superseded(engine)
            if dropped:
                logger.info("event refresh facts: deleted %d superseded fact row(s)", dropped)
            return stored

        async def scores() -> int:
            from halal_trader.core.llm import create_classifier_llm, spend
            from halal_trader.events.llm_score import score_all

            # Context-local: the bot's own calls stay on the bot's meter.
            with spend.metered(spend.research_meter(engine, settings)):
                return await score_all(
                    create_classifier_llm(settings),
                    engine,
                    model=settings.llm.classifier_model,
                    max_pairs=5000,
                )

        steps = [
            ("news", news),
            ("news_symbols", news_symbols),
            ("filings", filings),
            ("filings_all", filings_all),
            ("eps", eps),
            ("insiders", insiders),
            ("facts", facts),
            ("llm_scores", scores),
        ]
        for name, step in steps:
            try:
                run.counts[name] = await step()
            except Exception as exc:  # noqa: BLE001 -- each step reports, the next still runs
                logger.error("event refresh %s failed: %r", name, exc)
                run.errors.append(f"events {name}: {exc!r}"[:300])
    finally:
        await sec.aclose()
    return run
