"""Keeping the event store current, each evening (called by research/daily.py).

The backfills fill history once; this tops it up so the forward record --
the only evidence a strategy cannot have been fitted to -- has no gaps:

* news of the last week (finished days are skipped, so normally one day);
* every covered company's **recent** SEC filings, weekly (older pages
  never change), each new one stamped from its EDGAR header;
* EPS facts again for companies that filed a 10-Q or 10-K in the last week;
* any insider-transaction quarter SEC has published since the last run;
* earnings facts from the new headlines (every headline again after a
  parser change, then the superseded parser's facts are deleted, except in
  a block of :func:`keeping_superseded`), and LLM scores for new company
  headlines (research budget pool; stops at its cap).

Each step reports its own error; none blocks the others.
"""

from __future__ import annotations

import logging
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta
from typing import Any

from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncEngine

logger = logging.getLogger(__name__)

FILINGS_EVERY = timedelta(days=7)
# EDGAR header requests per filings refresh (about 0.4 s each: 7 minutes at
# most). A week brings 320 new filings at the median, 1,040 at the 90th
# percentile and up to 1,600 (2023-2026). Replayed week by week over those
# years, 1,000 a run and the catch-up leave no filing unchecked; 500 left
# 15% at the JSON time for good, earnings 8-Ks among them, because an
# earnings week's overflow was older than CATCH_UP before a run had
# requests to spare.
HEADER_BUDGET = 1000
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


async def _last_unit(engine: AsyncEngine, task: str) -> date | None:
    async with engine.connect() as conn:
        value = (
            await conn.execute(
                text("SELECT max(done_at) FROM backfill_progress WHERE task = :t"), {"t": task}
            )
        ).scalar()
    return value.date() if value is not None else None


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
    for cik, symbol in sorted(companies.items()):
        subs = await sec.submissions(cik)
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
    if today is not None and budget > 0:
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


async def recent_reporters(engine: AsyncEngine, since: date) -> dict[int, str]:
    from halal_trader.events.history import covered_companies

    companies = await covered_companies(engine)
    by_symbol = {s: c for c, s in companies.items()}
    async with engine.connect() as conn:
        rows = await conn.execute(
            text(
                "SELECT DISTINCT symbol FROM events WHERE kind IN ('10-q', '10-k') "
                "AND published_at >= :d"
            ),
            {"d": since},
        )
        return {by_symbol[r.symbol]: r.symbol for r in rows if r.symbol in by_symbol}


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

        async def filings() -> int:
            last = await _last_unit(engine, "filings-refresh")
            if last is not None and today - last < FILINGS_EVERY:
                return 0
            n = await refresh_filings(engine, sec, companies, today=today)
            await _mark(engine, "filings-refresh", today.isoformat(), n)
            return n

        async def eps() -> int:
            reporters = await recent_reporters(engine, today - timedelta(days=7))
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
            ("filings", filings),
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
