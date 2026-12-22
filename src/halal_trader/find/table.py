"""The day's table: every halal stock with the figures the lenses read, at the
newest close on file, and what each lens holds on it.

Nothing is fetched: the screen, the filings' numbers and the daily closes are all
stored already, so the table costs a few queries. It is dated by its ``session``,
the newest one most of the halal names have a close for.

Figures are rounded here, once, and the lenses and medians are worked out on the
rounded ones: the phone applies the same rules to the same numbers and must reach
the same lists.

What "joined" and "left" compare is the table a session earlier: that session's
closes, and the names and grades of the screen that stood then. The filings' figures
are today's on both sides, so a new report shows as a change only through the price.
"""

from __future__ import annotations

import asyncio
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import date, timedelta
from typing import Any, Final

from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncEngine

from halal_trader.compliance.aaoifi import grade
from halal_trader.compliance.sectors import company_sector
from halal_trader.find import lenses, shelf
from halal_trader.find.lenses import Lens
from halal_trader.portfolio import stock_numbers
from halal_trader.portfolio.home import clean_name

SCREENS: Final = 12  # how many past screens a stock's grade is shown over
YEAR: Final = 252  # sessions
QUARTER: Final = 63
SPAN: Final = timedelta(days=400)
MOST: Final = 0.8  # of the halal names must have a close for a session to be the table's
QUIET: Final = 5  # sessions without a close, and a stock is no longer trading
SCALE: Final = 200  # the drawn prices run 0 to this
RATIOS: Final = (
    "market_cap",
    "pe",
    "fcf_yield",
    "roe",
    "gross_margin",
    "operating_margin",
    "revenue_growth",
)


class NoTable(RuntimeError):
    """No screen, or no closes, to make a table from."""


@dataclass(frozen=True)
class Raw:
    """What the queries read, before any figure is made."""

    screens: list[date]  # newest first
    history: Mapping[str, Mapping[date, str]]  # symbol -> screen -> grade or verdict
    rows: Sequence[Any]  # the newest screen's halal names with their numbers
    closes: Mapping[str, Sequence[tuple[date, float]]]  # oldest first
    names: Mapping[str, str]


def _sig(x: float | None, digits: int = 5) -> float | None:
    return None if x is None else float(f"{x:.{digits}g}")


async def read(engine: AsyncEngine, *, on_or_before: date, also: Sequence[str] = ()) -> Raw:
    """``also``: symbols whose past verdicts are wanted even if no recent screen passed them."""
    async with engine.connect() as conn:
        screens = [
            r[0]
            for r in (
                await conn.execute(
                    text(
                        "SELECT DISTINCT as_of FROM halal_screen_results "
                        "WHERE as_of <= :d ORDER BY as_of DESC LIMIT :n"
                    ),
                    {"d": on_or_before, "n": SCREENS},
                )
            ).all()
        ]
        if not screens:
            raise NoTable("no halal screen is on file")
        past = (
            await conn.execute(
                text(
                    "SELECT as_of, symbol, verdict, metrics FROM halal_screen_current "
                    "WHERE as_of = ANY(:d)"
                ),
                {"d": screens},
            )
        ).all()
        rows = (
            await conn.execute(
                text(
                    "SELECT h.symbol, h.sic_description, h.metrics, n.raw "
                    "FROM halal_screen_current h LEFT JOIN stock_numbers n USING (symbol) "
                    "WHERE h.as_of = :d AND h.verdict = 'halal' ORDER BY h.symbol"
                ),
                {"d": screens[0]},
            )
        ).all()
        halal = [r.symbol for r in rows]
        bars = (
            await conn.execute(
                text(
                    "SELECT symbol, day, close FROM daily_bars WHERE adjustment = 'all' "
                    "AND symbol = ANY(:s) AND day > :f AND day <= :t AND close > 0 "
                    "ORDER BY symbol, day"
                ),
                {"s": halal, "f": on_or_before - SPAN, "t": on_or_before},
            )
        ).all()
        history: dict[str, dict[date, str]] = {}
        for r in past:
            graded = grade(r.verdict, r.metrics or {})
            history.setdefault(r.symbol, {})[r.as_of] = graded.letter if graded else r.verdict
        wanted = {s for s, h in history.items() if any(v in lenses.GRADES for v in h.values())}
        named = (
            await conn.execute(
                text("SELECT symbol, name FROM market_assets WHERE symbol = ANY(:s)"),
                {"s": sorted(wanted | set(also) | set(halal))},
            )
        ).all()
    closes: dict[str, list[tuple[date, float]]] = {}
    for b in bars:
        closes.setdefault(b.symbol, []).append((b.day, float(b.close)))
    return Raw(
        screens,
        {s: h for s, h in history.items() if s in wanted or s in set(also)},
        rows,
        closes,
        {r.symbol: clean_name(r.name) or r.symbol for r in named},
    )


def session_of(raw: Raw) -> date:
    """The newest session most halal names have a close for."""
    counts: dict[date, int] = {}
    for rows in raw.closes.values():
        for day, _ in rows[-10:]:
            counts[day] = counts.get(day, 0) + 1
    full = [d for d, n in counts.items() if n >= MOST * len(raw.rows)]
    if not full:
        raise NoTable("no session has the halal names' closes")
    return max(full)


def _return(closes: Sequence[float], sessions: int) -> float | None:
    return closes[-1] / closes[-1 - sessions] - 1 if len(closes) > sessions else None


def _shares_price(metrics: Mapping[str, Any], close: float, at_screen: float | None) -> float:
    """``close`` in the shares the screen counted. The closes on file follow a split at
    once and the share count only at the next screen: between the two, ten shares for
    one would read as a P/E of a tenth."""
    price = metrics.get("price")
    if not price or not at_screen:
        return close
    ratio = float(price) / at_screen
    return close if 0.8 < ratio < 1.25 else close * ratio  # nearer 1: a dividend, a day apart


def _figures(r: Any, closes: Sequence[float], at_screen: float | None) -> dict[str, Any]:
    """One stock's figures at the last of ``closes``."""
    m = r.metrics or {}
    made = stock_numbers.ratios(
        r.raw or {},
        price=_shares_price(m, closes[-1], at_screen),
        shares=m.get("shares_outstanding"),
        debt=m.get("interest_bearing_debt"),
    )
    return {
        "close": _sig(closes[-1], 6),
        "change": _sig(_return(closes, 1)),
        "r3m": _sig(_return(closes, QUARTER)),
        "r1y": _sig(_return(closes, YEAR - 1)),
        "from_high": _sig(closes[-1] / max(closes[-YEAR:]) - 1),
        **{k: _sig(made[k]) for k in RATIOS},
    }


def _drawn(closes: Sequence[float]) -> dict[str, Any]:
    """The year every fifth session and the last three months every session, on one
    scale of 0 to ``SCALE``; ``sessions`` says how much of a year there is."""
    year = list(closes[-YEAR:])
    lo, hi = min(year), max(year)
    span = (hi - lo) or 1.0
    at = [round((c - lo) / span * SCALE) for c in year]
    return {"sessions": len(year), "year": at[::5], "quarter": at[-QUARTER - 1 :]}


def rows_at(raw: Raw, session: date, *, screen: date) -> list[dict[str, Any]]:
    """The table's rows at ``session``: the names ``screen`` held halal that still trade."""
    sessions = sorted({d for rows in raw.closes.values() for d, _ in rows if d <= session})
    trading = sessions[-QUIET:][0]
    out = []
    for r in raw.rows:
        letter = raw.history.get(r.symbol, {}).get(screen)
        dated = [(d, c) for d, c in raw.closes.get(r.symbol, ()) if d <= session]
        if not dated or dated[-1][0] < trading or letter in (None, "not_halal", "doubtful"):
            continue
        closes = [c for _, c in dated]
        at_screen = next((c for d, c in reversed(dated) if d <= raw.screens[0]), None)
        graded = grade("halal", r.metrics or {})
        out.append(
            {
                "symbol": r.symbol,
                "sector": company_sector(r.symbol, r.sic_description),
                "grade": letter if letter in lenses.GRADES else None,
                "grade_use": _sig(graded.use, 4) if graded else None,
                "tightest": graded.tightest if graded else None,
                **_figures(r, closes, at_screen),
            }
        )
    return out


def _lens_view(
    lens: Lens,
    now: tuple[list[dict[str, Any]], lenses.Medians],
    before: tuple[list[dict[str, Any]], lenses.Medians] | None,
) -> dict[str, Any]:
    held = [r["symbol"] for r in lenses.run(now[0], lens.rules, lens.sort, now[1])]
    was = (
        {r["symbol"] for r in lenses.run(before[0], lens.rules, lens.sort, before[1])}
        if before
        else set(held)
    )
    return {
        "id": lens.id,
        "name": lens.name,
        "ar": lens.ar,
        "why": lens.why,
        "rules": dict(lens.rules),
        "sort": lens.sort,
        "cloth": lens.cloth,
        "symbols": held,
        "joined": [s for s in held if s not in was],
        "left": sorted(was - set(held)),
    }


def make(raw: Raw, own: Sequence[Lens], stars: Sequence[str]) -> dict[str, Any]:
    """The whole answer, from what was read. Pure: a test gives it rows of its own."""
    session = session_of(raw)
    days = sorted({d for rows in raw.closes.values() for d, _ in rows if d < session})
    previous = days[-1] if days else None
    now = rows_at(raw, session, screen=raw.screens[0])
    here = lenses.medians(now)
    # the screen that stood a session ago: usually the same one, as it runs weekly
    stood = next((d for d in raw.screens if previous and d <= previous), None)
    before = None
    if previous and stood:
        then = rows_at(raw, previous, screen=stood)
        before = (then, lenses.medians(then))
    filed = {r.symbol: (r.raw or {}).get("filed") for r in raw.rows}
    stocks = []
    for row in sorted(now, key=lambda r: (-(r["market_cap"] or 0.0), r["symbol"])):
        s = row["symbol"]
        closes = [c for d, c in raw.closes[s] if d <= session]
        past = raw.history.get(s, {})
        stocks.append(
            {
                **row,
                "name": raw.names.get(s, s),
                "filed": filed.get(s),
                "history": [past.get(d) for d in raw.screens],
                **_drawn(closes),
            }
        )
    held = {r["symbol"] for r in now}
    return {
        "session": session.isoformat(),
        "previous": previous.isoformat() if previous else None,
        "screen": raw.screens[0].isoformat(),
        "screens": [d.isoformat() for d in raw.screens],
        "stocks": stocks,
        "medians": {k: dict(v) for k, v in here.sector.items()},
        "year_median": here.year,
        "lenses": [_lens_view(x, (now, here), before) for x in (*lenses.LENSES, *own)],
        "gone": [
            {"symbol": s, "name": raw.names.get(s, s), "history": [h.get(d) for d in raw.screens]}
            for s, h in sorted(raw.history.items())
            if s not in held
        ],
        "stars": list(stars),
    }


async def build(engine: AsyncEngine, store: shelf.Shelf, *, today: date) -> dict[str, Any]:
    stars = store.stars()
    raw = await read(engine, on_or_before=today, also=stars)
    return await asyncio.to_thread(make, raw, store.own(), stars)
