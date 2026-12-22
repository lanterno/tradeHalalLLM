"""Has a lens worked? Each evening its first ten are kept as they stood, and later
set against the average halal stock.

``keep`` writes one file per closed session: every lens's first ten (with the
rules that chose them) and the names the screen held halal, once, never changed.

``build`` scores them 1, 3, 6 and 12 months after: the mean return of the ten,
equally weighted, minus the mean return of every name halal that evening, both
from the stored closes adjusted for splits and dividends. A name that stopped
trading keeps its last close, on both sides, so a lens that picked it does not
look better for its disappearance; one that only trades less keeps its bars coming
(``research/daily.py`` goes on fetching every name lately halal). Nothing scored is
stored: it is worked out from the files and ``daily_bars``, so it always uses the
newest bars.

Evenings overlap: twenty evenings a month apart from their checks share most of
their days, so they are far from twenty answers. The page says how many evenings
stand behind a figure and this module claims nothing about chance.
"""

from __future__ import annotations

import logging
from bisect import bisect_right
from collections.abc import Mapping, Sequence
from datetime import UTC, date, datetime, timedelta
from statistics import fmean
from typing import Any, Final

from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncEngine

from halal_trader.find import lenses, table
from halal_trader.find.lenses import Lens
from halal_trader.find.shelf import Shelf
from halal_trader.market_hours import MARKET_TZ, previous_trading_day
from halal_trader.portfolio.market_board import session_complete
from halal_trader.portfolio.stock_record import AGAINST, months_after

logger = logging.getLogger(__name__)

CHECKS: Final = (1, 3, 6, 12)
LOOK_EVERY_S: Final = 600
SETTLE: Final = timedelta(minutes=25)


# ── the evening ───────────────────────────────────────────────────────


def evening(made: Mapping[str, Any]) -> dict[str, Any]:
    """What one session's table leaves behind."""
    by = {s["symbol"]: s for s in made["stocks"]}
    return {
        "session": made["session"],
        "screen": made["screen"],
        "kept_at": datetime.now(UTC).isoformat(),
        "halal": sorted(by),
        "lenses": {
            x["id"]: {
                "name": x["name"],
                "rules": x["rules"],
                "sort": x["sort"],
                "count": len(x["symbols"]),
                "first": [
                    {"symbol": s, "value": by[s][x["sort"]]} for s in x["symbols"][: lenses.FIRST]
                ],
            }
            for x in made["lenses"]
        },
    }


def due(shelf: Shelf, now: datetime) -> date | None:
    """The newest closed session, when its lists are not yet kept. Only the newest: an
    evening missed cannot be written later, as the numbers on file have moved on."""
    day = now.astimezone(MARKET_TZ).date()
    session = previous_trading_day(day + timedelta(days=1))
    if not session_complete(session, now):
        session = previous_trading_day(session)
    return None if session in shelf.kept_days() else session


async def _settled(engine: AsyncEngine, session: date, now: datetime) -> bool:
    """Whether the evening's bars have been left alone for ``SETTLE``. They arrive in
    parts, and a stock that split has its whole past written again after them: a list
    kept in between would hold a fall that never happened, for good."""
    async with engine.connect() as conn:
        last = (
            await conn.execute(
                text(
                    "SELECT max(fetched_at) FROM daily_bars WHERE adjustment = 'all' AND day = :d"
                ),
                {"d": session},
            )
        ).scalar()
    return last is not None and bool(now - last >= SETTLE)


async def keep(engine: AsyncEngine, shelf: Shelf, now: datetime) -> date | None:
    """Keep tonight's lists once the session's closes are on file and at rest; None when
    there is nothing to keep yet."""
    session = due(shelf, now)
    if session is None or not await _settled(engine, session, now):
        return None
    made = await table.build(engine, shelf, today=session)
    if made["session"] != session.isoformat():
        return None  # only some of its bars are here
    return session if shelf.keep(session, evening(made)) else None


# ── the score ─────────────────────────────────────────────────────────


async def _closes(
    engine: AsyncEngine, symbols: Sequence[str], days: Sequence[date]
) -> dict[date, dict[str, float]]:
    """Each day's last close on or before it, by symbol. One read for all the days."""
    async with engine.connect() as conn:
        rows = (
            await conn.execute(
                text(
                    "SELECT symbol, day, close FROM daily_bars WHERE adjustment = 'all' "
                    "AND symbol = ANY(:s) AND day BETWEEN :a AND :b AND close > 0 "
                    "ORDER BY symbol, day"
                ),
                {"s": list(symbols), "a": min(days) - timedelta(days=7), "b": max(days)},
            )
        ).all()
    by: dict[str, tuple[list[date], list[float]]] = {}
    for r in rows:
        dates, prices = by.setdefault(r.symbol, ([], []))
        dates.append(r.day)
        prices.append(float(r.close))
    return {
        day: {s: p[n - 1] for s, (d, p) in by.items() if (n := bisect_right(d, day))}
        for day in set(days)
    }


def _mean_return(
    names: Sequence[str], a: Mapping[str, float], b: Mapping[str, float]
) -> float | None:
    got = [b[s] / a[s] - 1 for s in names if s in a and s in b]
    return fmean(got) if got else None


def _run(evenings: Sequence[dict[str, Any]], lens: Lens) -> list[dict[str, Any]]:
    """The unbroken run of evenings, to the newest, that this lens's rules and order chose.
    A lens given other rules is another lens, and one changed back starts again too."""
    out = []
    for e in reversed(evenings):
        k = e["lenses"].get(lens.id)
        if k is None or k["rules"] != dict(lens.rules) or k["sort"] != lens.sort:
            break
        out.append(e)
    return out[::-1]


async def build(engine: AsyncEngine, shelf: Shelf, *, today: date) -> dict[str, Any]:
    evenings = [e for d in shelf.kept_days() if (e := shelf.kept(d)) is not None]
    async with engine.connect() as conn:
        newest = (
            await conn.execute(text("SELECT max(day) FROM daily_bars WHERE adjustment = 'all'"))
        ).scalar()

    # evening -> months -> (start, end), for the checks that have come
    spans: dict[str, dict[int, tuple[date, date]]] = {}
    for e in evenings:
        start = date.fromisoformat(e["session"])
        for months in CHECKS:
            on = months_after(start, months)
            if newest is not None and on <= today and newest >= on:
                spans.setdefault(e["session"], {})[months] = (start, on)
    days = [d for by in spans.values() for pair in by.values() for d in pair]
    names = sorted({s for e in evenings if e["session"] in spans for s in e["halal"]})
    closes = await _closes(engine, names, days) if days else {}
    halal = {e["session"]: e["halal"] for e in evenings}
    average = {
        (session, months): _mean_return(halal[session], closes[a], closes[b])
        for session, by in spans.items()
        for months, (a, b) in by.items()
    }

    out = []
    for lens in (*lenses.LENSES, *shelf.own()):
        mine = _run(evenings, lens)
        checks = []
        for months in CHECKS:
            gaps = []
            for e in mine:
                span = spans.get(e["session"], {}).get(months)
                theirs = average.get((e["session"], months))
                first = [f["symbol"] for f in e["lenses"][lens.id]["first"]]
                if span is None or theirs is None:
                    continue
                ours = _mean_return(first, closes[span[0]], closes[span[1]])
                if ours is not None:
                    gaps.append(ours - theirs)
            mean = fmean(gaps) if gaps else None
            checks.append(
                {
                    "months": months,
                    "first_on": months_after(
                        date.fromisoformat(mine[0]["session"]), months
                    ).isoformat()
                    if mine
                    else None,
                    "evenings": len(gaps),
                    "ahead": sum(g > 0 for g in gaps),
                    "mean": round(mean, 4) if mean is not None else None,
                }
            )
        out.append(
            {
                "id": lens.id,
                "since": mine[0]["session"] if mine else None,
                "evenings": len(mine),
                "newest": mine[-1]["lenses"][lens.id]["first"] if mine else [],
                "checks": checks,
            }
        )
    return {
        "against": AGAINST,
        "first": lenses.FIRST,
        "since": evenings[0]["session"] if evenings else None,
        "newest": evenings[-1]["session"] if evenings else None,
        "evenings": len(evenings),
        "lenses": out,
    }


async def nightly(engine: AsyncEngine, shelf: Shelf) -> None:
    """Forever: keep each evening's lists once its closes are on file."""
    import asyncio

    from halal_trader.core import heartbeat
    from halal_trader.market_hours import now_eastern

    while True:
        try:
            day = await keep(engine, shelf, now_eastern())
            if day is not None:
                logger.info("find: %s kept", day)
            await heartbeat.beat(engine, "find.nightly")
        except asyncio.CancelledError:
            raise
        except table.NoTable as exc:
            logger.info("find: nothing to keep: %s", exc)
        except Exception as exc:  # noqa: BLE001 -- tried again at the next look
            logger.warning("find: the evening was not kept: %r", exc)
        await asyncio.sleep(LOOK_EVERY_S)
