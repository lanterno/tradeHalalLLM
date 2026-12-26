"""Is what a page shows older than it should be? One finished sentence, or None.

The market pages show the date of their data, and a reader does not know that a newer
session was due. The rules for that are here, once: the phone and the website print the
sentence as it stands, and the Operations page judges the daily bars by the same
``owed_close``. A weekend, a holiday and a half day are not late.

The sentence is worked out at each request, never kept with the answer it is about.
Only the first that applies is said: prices, then the halal list, then the news.
"""

from __future__ import annotations

from datetime import date, datetime, timedelta
from typing import Final

from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncEngine

from halal_trader.core import heartbeat as hb
from halal_trader.halal.strict import MAX_SCREEN_AGE
from halal_trader.market_hours import (
    MARKET_OPEN,
    MARKET_TZ,
    is_trading_day,
    last_close,
    previous_trading_day,
)

SETTLES: Final = timedelta(hours=1)  # after a close, before its session is missed


def owed_close(now: datetime) -> date:
    """The newest session whose closes a finished evening run should have stored."""
    today = now.astimezone(MARKET_TZ).date()
    job = hb.DAILY_JOBS[hb.RESEARCH]
    if is_trading_day(today) and now >= hb.scheduled_at(job, today) + job.grace:
        return today
    return previous_trading_day(today)


def closed_session(now: datetime) -> date:
    """The newest session that closed over an hour ago."""
    return last_close(now - SETTLES).date()


def _day(d: date) -> str:
    return f"{d.day} {d:%B}"


def _date(value: object) -> date | None:
    return date.fromisoformat(value) if isinstance(value, str) else None


def prices(shown: object, due: date) -> str | None:
    """``shown``: the session of the prices on the page, an ISO date or None."""
    session = _date(shown)
    if session is None or session >= due:
        return None
    return f"These prices are from {session:%A} {_day(session)}. Newer ones have not come yet."


def screen(shown: object, now: datetime) -> str | None:
    """``shown``: the date of the halal screen behind the page."""
    as_of = _date(shown)
    if as_of is None or now.astimezone(MARKET_TZ).date() - as_of <= MAX_SCREEN_AGE:
        return None
    return f"The halal list is from {_day(as_of)} and is due again."


def opening(shown: object, *, live: bool, news: datetime | None, now: datetime) -> str | None:
    """The Opening's; ``news``: when the newest article on file was published."""
    session = _date(shown)
    if session is None:
        return None
    if not live and session < closed_session(now):
        return f"This is {session:%A} {_day(session)}. The session after it has not come yet."
    since = datetime.combine(previous_trading_day(session), MARKET_OPEN, MARKET_TZ)
    if news is not None and news < since:
        day = _day(news.astimezone(MARKET_TZ).date())
        return f'No news has reached us since {day}, so "no news" here may be wrong.'
    return None


async def newest_news(engine: AsyncEngine, now: datetime) -> datetime | None:
    async with engine.connect() as conn:
        at = (
            await conn.execute(
                text(
                    "SELECT max(published_at) FROM events "
                    "WHERE kind = 'news' AND published_at <= :now"
                ),
                {"now": now},
            )
        ).scalar()
    return at if isinstance(at, datetime) else None
