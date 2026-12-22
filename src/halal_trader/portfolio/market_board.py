"""The home page's two market boxes: the halal stocks that moved most in the
latest session, and the ones that traded the most dollars.

Both read the full market's (SIP) daily bars, 16 minutes late as the free data
plan allows (``data/alpaca_market.py``), for every name the newest fresh screen
holds halal. Keeping to the screen is the point: the market's raw movers are
warrants and penny stocks that no strategy here may buy. Display only: nothing
trades on it.

A stock's "usual" volume is the mean of its 20 sessions before. While the
session is still open the day's volume is part of a day, so the board says
whether the session is ``complete``.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable, Mapping
from datetime import date, datetime, timedelta
from statistics import fmean, median
from typing import Any

from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncEngine

from halal_trader.compliance.sectors import company_sector
from halal_trader.data.alpaca_market import AlpacaMarketData, DailyBar
from halal_trader.execution.alpaca_http import SIP_EMBARGO
from halal_trader.halal import strict
from halal_trader.market_hours import (
    MARKET_OPEN,
    MARKET_TZ,
    effective_close_time,
    is_trading_day,
    next_trading_day,
    now_eastern,
)
from halal_trader.portfolio.home import clean_name

TOP = 8
USUAL_SESSIONS = 20
MIN_USUAL_SESSIONS = 10  # a newer listing has no "usual" yet
SPARK_SESSIONS = 21  # the line beside a mover: the day and the 20 before
LOOKBACK = timedelta(days=45)  # calendar days holding 21+ sessions, holidays included


def session_complete(session: date, now: datetime) -> bool:
    """Has ``session`` closed, and have its last 16 minutes become readable?"""
    closed = datetime.combine(session, effective_close_time(session), MARKET_TZ)
    return now >= closed + SIP_EMBARGO


def clock(now: datetime) -> dict[str, Any]:
    """Is the regular session open, and when does it close or next open?

    Not cached with the board: a phone reads it to say "open" or "closed".
    """
    now = now.astimezone(MARKET_TZ)
    day = now.date()
    if is_trading_day(day):
        opens = datetime.combine(day, MARKET_OPEN, MARKET_TZ)
        closes = datetime.combine(day, effective_close_time(day), MARKET_TZ)
        if opens <= now < closes:
            return {"open": True, "closes_at": closes.isoformat(), "opens_at": None}
        if now < opens:
            return {"open": False, "closes_at": None, "opens_at": opens.isoformat()}
    nxt = next_trading_day(day)
    return {
        "open": False,
        "closes_at": None,
        "opens_at": datetime.combine(nxt, MARKET_OPEN, MARKET_TZ).isoformat(),
    }


def rank(
    bars: Iterable[DailyBar],
    *,
    names: Mapping[str, str | None],
    sics: Mapping[str, str | None],
    issuers: Mapping[str, int | None],
    grades: Mapping[str, str | None] | None = None,
) -> dict[str, Any]:
    """The board, from each symbol's daily bars.

    Only symbols with a bar on the latest session count. Two share classes of
    one issuer (GOOG, GOOGL) show once: the one that traded more dollars.
    """
    by_symbol: dict[str, list[DailyBar]] = defaultdict(list)
    for bar in bars:
        by_symbol[bar.symbol].append(bar)
    if not by_symbol:
        return {"session": None, "rows": []}
    session = max(b.day for rows in by_symbol.values() for b in rows)

    lines: list[dict[str, Any]] = []
    for symbol, rows in by_symbol.items():
        rows.sort(key=lambda b: b.day)
        if rows[-1].day != session or len(rows) < 2 or rows[-2].close <= 0:
            continue
        day, before = rows[-1], rows[-USUAL_SESSIONS - 1 : -1]
        usual = fmean(b.volume for b in before) if len(before) >= MIN_USUAL_SESSIONS else None
        lines.append(
            {
                "symbol": symbol,
                "name": names.get(symbol) or symbol,
                "sector": company_sector(symbol, sics.get(symbol)),
                "grade": (grades or {}).get(symbol),
                "close": day.close,
                "change": day.close / rows[-2].close - 1,
                "volume": day.volume,
                "traded": day.close * day.volume,
                "vs_usual": day.volume / usual if usual else None,
                "closes": [b.close for b in rows[-SPARK_SESSIONS:]],
            }
        )

    # One line per issuer: the share class that traded more.
    best: dict[object, dict[str, Any]] = {}
    for line in lines:
        key = issuers.get(line["symbol"]) or line["symbol"]
        if key not in best or line["traded"] > best[key]["traded"]:
            best[key] = line
    return {"session": session, "rows": list(best.values())}


def board_view(ranked: dict[str, Any], *, now: datetime) -> dict[str, Any]:
    """What the page shows: the three top lists and the day's breadth."""
    session: date | None = ranked["session"]
    rows: list[dict[str, Any]] = ranked["rows"]
    ratios = [r["vs_usual"] for r in rows if r["vs_usual"] is not None]
    by_symbol = sorted(rows, key=lambda r: r["symbol"])  # ties break the same way every time
    return {
        "session": session.isoformat() if session else None,
        "complete": session_complete(session, now) if session else False,
        "count": len(rows),
        "rose": sum(r["change"] > 0 for r in rows),
        "fell": sum(r["change"] < 0 for r in rows),
        "median_vs_usual": median(ratios) if ratios else None,
        "rising": [r for r in sorted(by_symbol, key=lambda r: -r["change"]) if r["change"] > 0][
            :TOP
        ],
        "falling": [r for r in sorted(by_symbol, key=lambda r: r["change"]) if r["change"] < 0][
            :TOP
        ],
        "traded": sorted(by_symbol, key=lambda r: -r["traded"])[:TOP],
    }


async def build(
    engine: AsyncEngine,
    settings: Any,
    *,
    market: AlpacaMarketData | None = None,
    now: datetime | None = None,
) -> dict[str, Any]:
    """The board for the newest fresh screen's halal names, or why there is none."""
    now = now or now_eastern()
    today = now.astimezone(MARKET_TZ).date()
    as_of = await strict.newest_screen(engine, on_or_before=today)
    if as_of is None or today - as_of > strict.MAX_SCREEN_AGE:
        return {
            "screen": as_of.isoformat() if as_of else None,
            "unavailable": "no fresh halal screen",
        }
    screen = await strict.screen_rows(engine, as_of, halal_only=True)
    symbols = [r.symbol for r in screen]
    async with engine.connect() as conn:
        names = {
            r.symbol: clean_name(r.name)
            for r in await conn.execute(
                text("SELECT symbol, name FROM market_assets WHERE symbol = ANY(:s)"),
                {"s": symbols},
            )
        }

    client = market or AlpacaMarketData.from_settings(settings)
    try:
        # Adjusted for splits and dividends: a split inside the 20 sessions would
        # otherwise read as a crash. The newest close is the price that traded.
        bars = await client.daily_bars(symbols, start=today - LOOKBACK, adjustment="all")
    finally:
        if market is None:
            await client.aclose()

    ranked = rank(
        bars,
        names=names,
        sics={r.symbol: r.sic_description for r in screen},
        issuers={r.symbol: r.cik for r in screen},
        grades={r.symbol: r.grade for r in screen},
    )
    return {"screen": as_of.isoformat(), "screened": len(symbols), **board_view(ranked, now=now)}
