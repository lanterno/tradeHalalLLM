"""One stock's page, opened from the market boxes: its price history and what
an investor reads before holding it.

Display only: nothing trades on it. Prices are the full market's (SIP) bars,
16 minutes late as the free data plan allows. The company's numbers come from
its filings (``stock_numbers``), each beside the median of the halal companies
of its sector; its halal ratios are the newest screen's, beside their limits.

Two places, the deep dive and the note on what changed since, are written by a
model and are ``None`` until that reading exists; ``record`` will say how past
readings did against the halal average.
"""

from __future__ import annotations

import logging
import math
import re
from datetime import UTC, date, datetime, timedelta
from statistics import fmean, pstdev
from typing import Any, Final

from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncEngine

from halal_trader.compliance.aaoifi import (
    CASH_LIMIT,
    DEBT_LIMIT,
    IMPURE_INCOME_LIMIT,
    RECEIVABLES_LIMIT,
)
from halal_trader.compliance.foreign import grade_shown
from halal_trader.compliance.plain import read
from halal_trader.compliance.sectors import company_sector
from halal_trader.compliance.securities import COMPANY, kind_of
from halal_trader.data.alpaca_market import AlpacaMarketData, DailyBar, IntradayFrame
from halal_trader.halal import strict
from halal_trader.market_hours import MARKET_OPEN, MARKET_TZ, effective_close_time
from halal_trader.portfolio import stock_numbers, stock_record
from halal_trader.portfolio.home import clean_name
from halal_trader.portfolio.market_board import session_complete

logger = logging.getLogger(__name__)

SYMBOL: Final = re.compile(r"[A-Z][A-Z.]{0,9}")
BENCHMARK: Final = "SPUS"  # the S&P 500 Shariah fund: what "the halal market" did
DELAY_MINUTES: Final = 16

# Intraday ranges: (sessions shown, bar size). The calendar span read for
# them holds that many sessions whatever the holidays.
INTRADAY: Final[dict[str, tuple[int, IntradayFrame]]] = {"1D": (1, "5Min"), "1W": (5, "15Min")}
INTRADAY_SPAN: Final = timedelta(days=14)
# Daily and weekly ranges: (calendar span, bar size).
LONGER: Final[dict[str, tuple[timedelta, str]]] = {
    "1M": (timedelta(days=31), "1Day"),
    "3M": (timedelta(days=92), "1Day"),
    "1Y": (timedelta(days=366), "1Day"),
    "5Y": (timedelta(days=5 * 366), "1Week"),
}
RANGES: Final = (*INTRADAY, *LONGER)

YEAR_SESSIONS: Final = 252
MIN_RISK_SESSIONS: Final = 120  # fewer and a volatility or a beta says little
USUAL_SESSIONS: Final = 20
MIN_USUAL_SESSIONS: Final = 10
PRICE_SPAN: Final = timedelta(days=400)  # a year of sessions and the 20 before it


def valid_symbol(symbol: str) -> bool:
    return SYMBOL.fullmatch(symbol) is not None


# ── the chart ─────────────────────────────────────────────────────────


def _regular(t: datetime, days: set[date]) -> bool:
    local = t.astimezone(MARKET_TZ)
    return local.date() in days and MARKET_OPEN <= local.time() < effective_close_time(local.date())


def intraday_points(raw: list[dict[str, Any]], sessions: list[date]) -> list[dict[str, Any]]:
    """Bars of the regular sessions only: the extended hours trade thinly and jump."""
    days = set(sessions)
    out = []
    for bar in raw:
        t = datetime.fromisoformat(str(bar["t"]).replace("Z", "+00:00"))
        if _regular(t, days):
            out.append(
                {"t": t.astimezone(UTC).isoformat().replace("+00:00", "Z"), "c": float(bar["c"])}
            )
    return out


async def history(
    market: AlpacaMarketData, symbol: str, span: str, *, now: datetime
) -> dict[str, Any]:
    """The points of one range, and the close they are measured from (``base``).

    For a day or a week ``base`` is the close of the session before; for a
    longer range, the first point. Intraday bars are as traded; daily bars are
    adjusted for splits, so a split does not read as a crash.
    """
    today = now.astimezone(MARKET_TZ).date()
    out: dict[str, Any] = {"symbol": symbol, "range": span, "delay_minutes": DELAY_MINUTES}
    if span in INTRADAY:
        n, frame = INTRADAY[span]
        daily = sorted(
            await market.daily_bars([symbol], start=today - INTRADAY_SPAN, adjustment="split"),
            key=lambda b: b.day,
        )
        if not daily:
            return {**out, "frame": frame, "points": [], "base": None}
        sessions = [b.day for b in daily[-n:]]
        start = datetime.combine(sessions[0], MARKET_OPEN, MARKET_TZ)
        end = datetime.combine(sessions[-1], effective_close_time(sessions[-1]), MARKET_TZ)
        raw = await market.minute_bars_many(
            [symbol], start=start.astimezone(UTC), end=end.astimezone(UTC), timeframe=frame
        )
        return {
            **out,
            "frame": frame,
            "points": intraday_points(raw.get(symbol, []), sessions),
            "base": daily[-n - 1].close if len(daily) > n else None,
            "sessions": [d.isoformat() for d in sessions],
            "complete": session_complete(sessions[-1], now),
        }
    length, size = LONGER[span]
    bars = sorted(
        await market.daily_bars([symbol], start=today - length, adjustment="split", timeframe=size),
        key=lambda b: b.day,
    )
    points = [{"t": b.day.isoformat(), "c": b.close} for b in bars]
    return {
        **out,
        "frame": size,
        "points": points,
        "base": points[0]["c"] if points else None,
    }


# ── the quote and the risk ────────────────────────────────────────────


def quote(bars: list[DailyBar], *, now: datetime) -> dict[str, Any] | None:
    """The newest close, its change, the 52-week range and the volume against usual.
    While the session is not ``complete``, its close and volume are those so far."""
    if not bars:
        return None
    last = bars[-1]
    prev = bars[-2] if len(bars) > 1 else None
    year = [b for b in bars if b.day > last.day - timedelta(days=365)]
    before = bars[-1 - USUAL_SESSIONS : -1]
    usual = fmean(b.volume for b in before) if len(before) >= MIN_USUAL_SESSIONS else None
    return {
        "session": last.day.isoformat(),
        "complete": session_complete(last.day, now),
        "close": last.close,
        "change": last.close / prev.close - 1 if prev and prev.close else None,
        # Beside a session not finished, whose "close" is only its price so far.
        "previous": {"session": prev.day.isoformat(), "close": prev.close} if prev else None,
        "low_52w": min(b.low for b in year),
        "high_52w": max(b.high for b in year),
        "volume": last.volume,
        "usual_volume": usual,
    }


def _returns(closes: list[float]) -> list[float]:
    return [math.log(b / a) for a, b in zip(closes, closes[1:], strict=False) if a > 0 and b > 0]


def risk(bars: list[DailyBar], bench: list[DailyBar]) -> dict[str, Any] | None:
    """Over the last year of sessions: how much it swings, its worst fall from
    a high, how much it moves with the halal market (beta), and the year's
    return beside that market's. Dividends are counted (bars adjusted for them)."""
    year = bars[-YEAR_SESSIONS:]  # the 1Y chart's sessions, so both say the same year
    if len(year) < MIN_RISK_SESSIONS:
        return None
    closes = [b.close for b in year]
    peak, worst = closes[0], 0.0
    for c in closes:
        peak = max(peak, c)
        worst = min(worst, c / peak - 1)
    mine = dict(zip((b.day for b in year[1:]), _returns(closes), strict=False))
    by_day = {b.day: b.close for b in bench}
    days = [b.day for b in year if b.day in by_day]
    theirs = dict(zip(days[1:], _returns([by_day[d] for d in days]), strict=False))
    shared = [d for d in mine if d in theirs]
    beta = None
    if len(shared) >= MIN_RISK_SESSIONS:
        x = [theirs[d] for d in shared]
        y = [mine[d] for d in shared]
        mx, my = fmean(x), fmean(y)
        var = sum((a - mx) ** 2 for a in x)
        if var > 0:
            beta = sum((a - mx) * (b - my) for a, b in zip(x, y, strict=True)) / var
    bench_year = [by_day[d] for d in days]
    return {
        "sessions": len(year) - 1,
        "volatility": pstdev(mine.values()) * math.sqrt(YEAR_SESSIONS),
        "max_drawdown": worst,
        "beta": beta,
        "return": closes[-1] / closes[0] - 1,
        "benchmark": BENCHMARK,
        "benchmark_return": bench_year[-1] / bench_year[0] - 1 if len(bench_year) > 1 else None,
    }


# ── the halal screen ──────────────────────────────────────────────────

LIMITS: Final = (
    ("debt_ratio", "Interest-bearing debt / market value", DEBT_LIMIT),
    ("cash_ratio", "Cash and interest-bearing securities / market value", CASH_LIMIT),
    ("receivables_ratio", "Receivables / market value", RECEIVABLES_LIMIT),
    ("impure_income_ratio", "Interest income / revenue", IMPURE_INCOME_LIMIT),
)


def halal_view(row: Any) -> dict[str, Any]:
    """The screen's verdict and grade, in plain words too (compliance/plain.py), what the
    halal funds say, each ratio beside its limit, and the share of a dividend to give
    away (the interest share of revenue; 5% when unknown)."""
    m = row.metrics or {}
    impure = m.get("impure_income_ratio")
    graded = grade_shown(row.verdict, row.reasons or [], m)
    said = read(row.verdict, row.reasons or [], m, row.name)
    return {
        "verdict": row.verdict,
        "state": said.state,
        "why": said.why,
        "funds": m.get("funds") if kind_of(row.name) in COMPANY else None,
        "grade": graded.letter if graded else None,
        "grade_use": round(graded.use, 4) if graded else None,
        "tightest": graded.tightest if graded else None,
        "screen": row.as_of.isoformat(),
        "reasons": [str(r) for r in (row.reasons or [])],
        "ratios": [
            {"key": key, "label": label, "value": m.get(key), "limit": limit}
            for key, label, limit in LIMITS
        ],
        # The interest income is ours, not the company's: cash times an assumed yield.
        "estimated": bool(m.get("impure_income_estimated")),
        "purify_share": impure if impure is not None else IMPURE_INCOME_LIMIT,
    }


# ── the page ──────────────────────────────────────────────────────────


async def _screen_row(engine: AsyncEngine, as_of: date, symbol: str) -> Any:
    async with engine.connect() as conn:
        return (
            await conn.execute(
                text(
                    "SELECT h.as_of, h.symbol, h.verdict, h.cik, h.sic_description, h.metrics, "
                    "h.reasons, a.name FROM halal_screen_current h "
                    "LEFT JOIN market_assets a USING (symbol) "
                    "WHERE h.as_of = :d AND h.symbol = :s"
                ),
                {"d": as_of, "s": symbol},
            )
        ).first()


async def numbers(
    engine: AsyncEngine,
    row: Any,
    *,
    price: float | None,
    sec: Any | None,
    now: datetime,
) -> dict[str, Any] | None:
    """The company's numbers, read from the SEC when none are on file or they
    are older than a week (and kept); the stored ones when the SEC fails."""
    have = await stock_numbers.stored(engine, row.symbol)
    stale = have is None or now - have["computed_at"] > stock_numbers.STALE
    if stale and sec is not None and row.cik is not None:
        try:
            facts = (await sec.company_facts(int(row.cik))).get("us-gaap") or {}
            raw = stock_numbers.compute(facts)
            await stock_numbers.store(engine, row.symbol, int(row.cik), raw)
            have = {"raw": raw, "computed_at": now}
        except Exception as exc:  # noqa: BLE001 -- the page opens with what is on file
            logger.warning("stock page: %s's numbers not read: %r", row.symbol, exc)
    if have is None:
        return None
    m = row.metrics or {}
    mine = stock_numbers.ratios(
        have["raw"],
        price=price if price is not None else m.get("price"),
        shares=m.get("shares_outstanding"),
        debt=m.get("interest_bearing_debt"),
    )
    sector = company_sector(row.symbol, row.sic_description)
    peers = await stock_numbers.peers(engine, row.as_of, sector, row.symbol)
    return {
        "sector": sector,
        "period_end": have["raw"].get("period_end"),
        "filed": have["raw"].get("filed"),
        "read_at": have["computed_at"].isoformat(),
        "market_cap": mine["market_cap"],
        "groups": stock_numbers.view(mine, peers),
    }


async def page(
    engine: AsyncEngine,
    market: AlpacaMarketData,
    symbol: str,
    *,
    sec: Any | None,
    now: datetime,
) -> dict[str, Any] | None:
    """The stock page, or None when the newest screen does not hold ``symbol``."""
    today = now.astimezone(MARKET_TZ).date()
    as_of = await strict.newest_screen(engine, on_or_before=today)
    if as_of is None:
        return None
    row = await _screen_row(engine, as_of, symbol)
    if row is None:
        return None
    bars = await market.daily_bars([symbol, BENCHMARK], start=today - PRICE_SPAN, adjustment="all")
    mine = sorted((b for b in bars if b.symbol == symbol), key=lambda b: b.day)
    bench = sorted((b for b in bars if b.symbol == BENCHMARK), key=lambda b: b.day)
    q = quote(mine, now=now)
    return {
        "symbol": symbol,
        "name": clean_name(row.name) or symbol,
        "sector": company_sector(row.symbol, row.sic_description),
        "industry": row.sic_description,
        "delay_minutes": DELAY_MINUTES,
        "quote": q,
        # The newest session the market has: the route judges by it whether the page is late.
        "market_session": bench[-1].day.isoformat() if bench else None,
        "risk": risk(mine, bench),
        "halal": halal_view(row),
        "numbers": await numbers(engine, row, price=q["close"] if q else None, sec=sec, now=now),
        # The deep dive and the note are added at each request (portfolio/stock_reading.py).
        "deep_dive": None,
        "deep_dive_status": "off",
        "note": None,
        "record": await stock_record.record(engine, symbol, today=today),
    }
