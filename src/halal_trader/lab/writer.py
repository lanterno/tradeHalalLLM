"""Writes the lab's sessions: once for the years before, then each session after its close.

Each session's names are those the newest screen dated before it holds halal,
with that screen's sector and grade; bars are Alpaca SIP 5-minute bars of the
regular session and the previous daily close, split-adjusted; news is the
events table's news and 8-Ks. The dashboard's process runs ``nightly`` (from
web/app.py): after the close and the 16-minute delay of the free plan, it
writes the session's file and puts every rule's paper result on it.
"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Callable
from datetime import UTC, date, datetime, time, timedelta
from pathlib import Path
from typing import Any, Final

from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncEngine

from halal_trader.lab import book, store
from halal_trader.market_hours import (
    MARKET_TZ,
    effective_close_time,
    is_trading_day,
    now_eastern,
    previous_trading_day,
)

logger = logging.getLogger(__name__)

AFTER_CLOSE: Final = timedelta(minutes=20)  # the 16-minute delay, and a little more
CATCH_UP: Final = 15  # sessions a restarted process fills in at most
LOOK_EVERY_S: Final = 600


async def _universe(engine: AsyncEngine) -> dict[date, dict[str, tuple[str, str]]]:
    """Every screen's halal names, with sector and grade."""
    from halal_trader.compliance.sectors import sector_of
    from halal_trader.halal.strict import all_screens

    return {
        d: {
            r.symbol: (sector_of(r.sic_description), r.grade or "")
            for r in rows
            if r.verdict == "halal"
        }
        for d, rows in (await all_screens(engine)).items()
    }


def _names_on(
    screens: dict[date, dict[str, tuple[str, str]]], day: date
) -> dict[str, tuple[str, str]]:
    known = [d for d in screens if d < day]
    return screens[max(known)] if known else {}


async def read_session(
    engine: AsyncEngine,
    market: Any,
    day: date,
    names: dict[str, tuple[str, str]],
    history: store.History,
    *,
    closes: dict[tuple[str, date], float] | None = None,
    until: datetime | None = None,
) -> store.Day:
    """One session from Alpaca and the events table; with ``until``, only the bars to then
    (the free plan refuses the last 15 minutes)."""
    prev = previous_trading_day(day)
    symbols = sorted(names)
    if closes is None:
        closes = {
            (b.symbol, b.day): b.close
            for b in await market.daily_bars(symbols, start=prev, end=prev, adjustment="split")
        }
    raw = await market.minute_bars_many(
        symbols,
        start=datetime.combine(day, store.OPEN, MARKET_TZ).astimezone(UTC),
        end=min(
            datetime.combine(day, time(16), MARKET_TZ), until or datetime.max.replace(tzinfo=UTC)
        ).astimezone(UTC),
        timeframe="5Min",
        adjustment="split",
    )
    a, b = store.news_window(day, prev)
    async with engine.connect() as conn:
        rows = (await conn.execute(text(store.NEWS_SQL), {"s": symbols, "a": a, "b": b})).all()
    news = store.news_minutes(((r.symbol, r.published_at) for r in rows), day, prev)
    kept = {
        s: (names[s][0], names[s][1], pc, store.bars_array(rows_))
        for s, rows_ in raw.items()
        if s in names and (pc := closes.get((s, prev))) is not None and pc > 0
    }
    return store.make_day(day, kept, news, history)


async def backfill(
    engine: AsyncEngine,
    market: Any,
    data_dir: Path,
    *,
    start: date,
    end: date,
    log: Callable[[str], None] | None = None,
) -> int:
    """Write every session in [start, end] not yet stored (with 30 sessions of warm-up
    before ``start`` for the history). Returns how many were written."""
    screens = await _universe(engine)
    history = store.History()
    written = 0
    day = start - timedelta(days=45)
    closes: dict[tuple[str, date], float] = {}
    loaded_to: date | None = None
    while day <= end:
        if not is_trading_day(day):
            day += timedelta(days=1)
            continue
        path = store.folder(data_dir) / f"{day.isoformat()}.npz"
        if path.exists():
            d = store.load(path)
        else:
            names = _names_on(screens, day)
            prev = previous_trading_day(day)
            if loaded_to is None or prev > loaded_to:
                hi = min(prev + timedelta(days=92), end)
                every = sorted(
                    {
                        s
                        for k, v in screens.items()
                        if prev - timedelta(days=120) <= k <= hi
                        for s in v
                    }
                )
                for b in await market.daily_bars(every, start=prev, end=hi, adjustment="split"):
                    closes[b.symbol, b.day] = b.close
                loaded_to = hi
            d = await read_session(engine, market, day, names, history, closes=closes)
            if day >= start:
                store.save(data_dir, d)
                written += 1
                if log is not None and day.month != prev.month:
                    log(f"{day:%Y-%m}: {len(d.symbols)} names")
        history.feed(d)
        day += timedelta(days=1)
    return written


def history_before(data_dir: Path, day: date) -> store.History:
    """The history a session needs, from the stored sessions before it."""
    h = store.History()
    for path in store.days(data_dir, end=day - timedelta(days=1))[-store.USUAL_SESSIONS :]:
        h.feed(store.load(path))
    return h


async def write_session(engine: AsyncEngine, market: Any, data_dir: Path, day: date) -> store.Day:
    screens = await _universe(engine)
    d = await read_session(
        engine, market, day, _names_on(screens, day), history_before(data_dir, day)
    )
    store.save(data_dir, d)
    return d


def due(data_dir: Path, now: datetime) -> list[date]:
    """Sessions closed (and past the delay) since the newest stored one, oldest first.

    Only when a stored session lies within the last CATCH_UP: a longer gap is the
    backfill's, which writes in order and carries each name's history from one
    session to the next (a session written out of order would have the wrong one)."""
    stored = {p.name[:10] for p in store.days(data_dir)}
    out: list[date] = []
    day = now.astimezone(MARKET_TZ).date()
    for _ in range(CATCH_UP * 2):
        if is_trading_day(day):
            closed = datetime.combine(day, effective_close_time(day), MARKET_TZ) + AFTER_CLOSE
            if day.isoformat() in stored:
                return sorted(out)[-CATCH_UP:]
            if now >= closed:
                out.append(day)
        day -= timedelta(days=1)
    return []  # nothing stored lately: the backfill's to write


async def nightly(engine: AsyncEngine, settings: Any, data_dir: Path) -> None:
    """Forever: write each closed session and put every rule's paper result on it."""
    from halal_trader.core import heartbeat
    from halal_trader.data.alpaca_market import AlpacaMarketData

    loop = asyncio.get_running_loop()
    for rule in await asyncio.to_thread(book.untested, data_dir):  # a restart cut it short
        loop.run_in_executor(book.TESTS, book.test, data_dir, rule)
    while True:
        try:
            for day in due(data_dir, now_eastern()):
                market = AlpacaMarketData.from_settings(settings)
                try:
                    d = await write_session(engine, market, data_dir, day)
                finally:
                    await market.aclose()
                ran = await asyncio.to_thread(book.paper, data_dir, day)
                logger.info(
                    "lab: %s stored (%d names), %d rules on paper", day, len(d.symbols), ran
                )
            await heartbeat.beat(engine, "lab.nightly")
        except asyncio.CancelledError:
            raise
        except Exception as exc:  # noqa: BLE001 -- tried again at the next look
            logger.warning("lab: the night's session was not written: %r", exc)
        await asyncio.sleep(LOOK_EVERY_S)
