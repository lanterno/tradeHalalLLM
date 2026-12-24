"""Every name's newest close and its last year, week by week: one read of the whole
screen, halal or not.

A reader who wants to know what a list of shares is worth, or which of them move
together, asks for everything and works it out where the list is kept. This side is
never told which names matter to anyone, and answers the same to every caller.

``close`` is as traded. ``weekly`` are the closes on the last session of each of
``weeks``, adjusted for splits and dividends: right for comparing one week with the
next, not for pricing a share. ``splits`` are the exchange's own notices, never worked
out from the prices: a company that hands a part of itself to its shareholders moves
the adjusted closes as a split does, and is not one. Null when they could not be read,
which is not the same as none.

``results``: around when a company next reports, a year of whole weeks (364 days)
after its notice of the same quarter last year. No company has confirmed any of them.
"""

from __future__ import annotations

import logging
from collections.abc import Mapping, Sequence
from datetime import date, datetime, timedelta
from typing import Any, Final

from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncEngine

from halal_trader.data.alpaca_market import Split
from halal_trader.find.table import NoTable
from halal_trader.halal import strict
from halal_trader.market_hours import MARKET_TZ

logger = logging.getLogger(__name__)

WEEKS: Final = 53  # closes: 52 moves
SPLITS_FROM: Final = date(2024, 1, 1)
BATCH: Final = 200  # symbols in one request
YEAR: Final = timedelta(days=364)
# A first word (a carmaker counts its deliveries), then the results themselves.
SAME_QUARTER: Final = timedelta(days=35)


def next_results(notices: Sequence[date], today: date) -> date | None:
    """Around when the next results come. Of notices close together the last counts:
    the one before was a first word on the same quarter."""
    days = sorted(set(notices))
    last = [d for d, after in zip(days, [*days[1:], None]) if not after or after - d > SAME_QUARTER]
    # a company that already spoke near the day it was expected is not awaited again
    ahead = [
        around
        for around in (d + YEAR for d in last)
        if around >= today and not any(abs(n - around) <= SAME_QUARTER for n in days)
    ]
    return min(ahead) if ahead else None


def make(
    *,
    screen: date,
    today: date,
    symbols: Sequence[str],
    newest: Mapping[str, tuple[date, float]],
    weekly: Mapping[str, Mapping[date, tuple[date, float]]],
    notices: Mapping[str, Sequence[date]],
    splits: Sequence[Split] | None,
) -> dict[str, Any]:
    """The answer, from what was read. ``weekly``: symbol -> Monday of the week -> its
    last session and close."""
    if not newest:
        raise NoTable("no closes are on file")
    mondays = sorted({m for held in weekly.values() for m in held})[-WEEKS:]
    ends = [max(held[m][0] for held in weekly.values() if m in held) for m in mondays]
    session = max(day for day, _ in newest.values())
    stocks = []
    for symbol in symbols:
        if symbol not in newest:
            continue
        day, close = newest[symbol]
        held = weekly.get(symbol, {})
        around = next_results(notices.get(symbol, ()), today)
        stocks.append(
            {
                "symbol": symbol,
                "close": round(close, 4),
                **({} if day == session else {"day": day.isoformat()}),
                "weekly": [float(f"{held[m][1]:.5g}") if m in held else None for m in mondays],
                **({"results": around.isoformat()} if around else {}),
            }
        )
    return {
        "screen": screen.isoformat(),
        "session": session.isoformat(),
        "weeks": [d.isoformat() for d in ends],
        "splits_from": SPLITS_FROM.isoformat(),
        "splits": None
        if splits is None
        else [
            {"symbol": s.symbol, "day": s.ex_date.isoformat(), "ratio": s.ratio}
            for s in sorted(splits, key=lambda s: (s.symbol, s.ex_date))
        ],
        "stocks": stocks,
    }


async def read_splits(market: Any, symbols: Sequence[str], today: date) -> list[Split] | None:
    """The exchange's notices since ``SPLITS_FROM``, or None when any part failed."""
    found: list[Split] = []
    try:
        for i in range(0, len(symbols), BATCH):
            found += await market.splits(symbols[i : i + BATCH], start=SPLITS_FROM, end=today)
    except Exception as exc:  # noqa: BLE001 -- said as "not known", never as "none"
        logger.warning("closes: splits not read: %r", exc)
        return None
    return found


async def build(engine: AsyncEngine, market: Any, *, today: date) -> dict[str, Any]:
    screen = await strict.newest_screen(engine, on_or_before=today)
    if screen is None:
        raise NoTable("no halal screen is on file")
    async with engine.connect() as conn:
        symbols = [
            r.symbol
            for r in await conn.execute(
                text("SELECT symbol FROM halal_screen_current WHERE as_of = :d ORDER BY symbol"),
                {"d": screen},
            )
        ]
        newest = {
            r.symbol: (r.day, float(r.close))
            for r in await conn.execute(
                text(
                    "SELECT DISTINCT ON (symbol) symbol, day, close FROM daily_bars "
                    "WHERE adjustment = 'raw' AND symbol = ANY(:s) AND close > 0 "
                    "AND day > :f AND day <= :t ORDER BY symbol, day DESC"
                ),
                {"s": symbols, "f": today - timedelta(days=30), "t": today},
            )
        }
        weekly: dict[str, dict[date, tuple[date, float]]] = {}
        for r in await conn.execute(
            text(
                "SELECT DISTINCT ON (symbol, date_trunc('week', day)) symbol, day, close, "
                "date_trunc('week', day)::date AS monday FROM daily_bars "
                "WHERE adjustment = 'all' AND symbol = ANY(:s) AND close > 0 "
                "AND day > :f AND day <= :t ORDER BY symbol, date_trunc('week', day), day DESC"
            ),
            {"s": symbols, "f": today - timedelta(weeks=WEEKS + 1), "t": today},
        ):
            weekly.setdefault(r.symbol, {})[r.monday] = (r.day, float(r.close))
        notices: dict[str, list[date]] = {}
        for r in await conn.execute(
            text(
                "SELECT symbol, published_at FROM events WHERE kind = '8-k' "
                "AND payload->'items' ? '2.02' AND symbol = ANY(:s) AND published_at > :f"
            ),
            {"s": symbols, "f": datetime.combine(today, datetime.min.time(), MARKET_TZ) - YEAR},
        ):
            notices.setdefault(r.symbol, []).append(r.published_at.astimezone(MARKET_TZ).date())
    return make(
        screen=screen,
        today=today,
        symbols=symbols,
        newest=newest,
        weekly=weekly,
        notices=notices,
        splits=await read_splits(market, symbols, today),
    )
