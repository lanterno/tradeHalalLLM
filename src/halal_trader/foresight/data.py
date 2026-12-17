"""What was known about each stock on each day, beside its prices.

Every array has the price panel's shape (agent/panel.py) and the same rule: the
value on day ``t`` uses only what was public by ``t``'s close. News and filings
after 16:00 New York belong to the next session. A trade on it is made at the
next open.

Known limits, so nobody reads more into a result than it holds: the accounts come
from the halal screen, quarterly before October 2026; insider trades stop at the
newest file the SEC has published, and are missing (not zero) after it.
"""

from __future__ import annotations

from collections import defaultdict
from datetime import date, datetime, time
from typing import Final

import numpy as np
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncEngine

from halal_trader.agent.panel import Floats, Panel
from halal_trader.events.sue import sue_observations
from halal_trader.halal.strict import all_screens
from halal_trader.market_hours import MARKET_TZ

CLOSE: Final = time(16, 0)
INSIDER_WINDOW: Final = 60  # sessions
NEWS_SHORT: Final = 5
NEWS_LONG: Final = 60

# name -> what it means, in the words an idea's author is given.
EXTRAS: Final[dict[str, str]] = {
    "surprise": "its last quarter's earnings against a year before, in its usual swings",
    "surprise_age": "sessions since those earnings were published",
    "insider_buys": "insiders who bought its shares with their own money, 60 sessions",
    "insider_sells": "insiders who sold its shares, 60 sessions",
    "news_burst": "its headlines a day over 5 sessions, against its own 60-session average",
    "size": "market value, log10 of dollars",
    "sales_to_value": "a year's sales over market value",
    "debt_to_value": "interest-bearing debt over market value",
    "cash_to_value": "cash and securities over market value",
    "sales_growth": "a year's sales against the figure known a year earlier, %",
}


def session_of(when: datetime, days: list[date], ordinals: np.ndarray) -> int | None:
    """The first session whose close comes after ``when``; None past the last one."""
    local = when.astimezone(MARKET_TZ)
    at = local.date().toordinal() + (local.time() >= CLOSE)
    i = int(np.searchsorted(ordinals, at))
    return i if i < len(days) else None


def _trailing_sum(x: Floats, n: int) -> Floats:
    total = np.cumsum(np.nan_to_num(x), axis=1, dtype=np.float64)
    out = total.copy()
    out[:, n:] -= total[:, :-n]
    out[:, : n - 1] = np.nan
    return out.astype(np.float32)


def carry_forward(x: Floats) -> Floats:
    """Each gap filled with the last value before it."""
    at = np.where(np.isnan(x), 0, np.arange(x.shape[1]))
    np.maximum.accumulate(at, axis=1, out=at)
    return np.take_along_axis(x, at, axis=1)


async def load_extras(engine: AsyncEngine, panel: Panel) -> dict[str, Floats]:
    shape = panel.close.shape
    days = panel.days
    ordinals = np.array([d.toordinal() for d in days])
    row = panel.row

    def empty() -> Floats:
        return np.full(shape, np.nan, dtype=np.float32)

    out = {name: empty() for name in EXTRAS}
    screens = await all_screens(engine)

    # A year's accounts as each screen knew them.
    ciks: dict[int, str] = {}
    sales, value, debt, cash = empty(), empty(), empty(), empty()
    async with engine.connect() as conn:
        for as_of in sorted(screens):
            t = int(np.searchsorted(ordinals, as_of.toordinal()))
            if t >= len(days):
                continue
            rows = await conn.execute(
                text(
                    "SELECT DISTINCT ON (symbol) symbol, cik, "
                    "CAST(metrics->>'revenue' AS float8) AS sales, "
                    "CAST(metrics->>'market_cap' AS float8) AS value, "
                    "CAST(metrics->>'interest_bearing_debt' AS float8) AS debt, "
                    "CAST(metrics->>'cash_and_securities' AS float8) AS cash "
                    "FROM halal_screen_results WHERE as_of = :d ORDER BY symbol, method DESC"
                ),
                {"d": as_of},
            )
            for r in rows:
                if (i := row.get(r.symbol)) is None:
                    continue
                if r.cik is not None:
                    ciks[int(r.cik)] = r.symbol
                for matrix, number in (
                    (sales, r.sales),
                    (value, r.value),
                    (debt, r.debt),
                    (cash, r.cash),
                ):
                    if number is not None:
                        matrix[i, t] = number

        bought: dict[tuple[int, int], set[str]] = defaultdict(set)
        sold: dict[tuple[int, int], set[str]] = defaultdict(set)
        newest = -1
        for r in await conn.execute(
            text(
                "SELECT symbol, kind, published_at, payload->'owners'->>0 AS owner FROM events "
                "WHERE kind IN ('insider_buy', 'insider_sell') AND symbol = ANY(:s) "
                "AND (kind = 'insider_buy' OR payload->>'plan_10b5_1' = 'false')"
            ),
            {"s": panel.symbols},
        ):
            if (when := session_of(r.published_at, days, ordinals)) is None:
                continue
            newest = max(newest, when)
            (bought if r.kind == "insider_buy" else sold)[row[r.symbol], when].add(str(r.owner))

        news = np.zeros(shape, dtype=np.float32)
        for r in await conn.execute(
            text(
                "SELECT symbol, "
                "((published_at AT TIME ZONE 'America/New_York') + interval '8 hours')::date AS d, "
                "count(*) AS n FROM events WHERE kind = 'news' AND symbol = ANY(:s) GROUP BY 1, 2"
            ),
            {"s": panel.symbols},
        ):
            t = int(np.searchsorted(ordinals, r.d.toordinal()))
            if t < len(days):
                news[row[r.symbol], t] += r.n

    with np.errstate(all="ignore"):
        value, sales = carry_forward(value), carry_forward(sales)
        out["size"] = np.log10(value).astype(np.float32)
        out["sales_to_value"] = sales / value
        out["debt_to_value"] = carry_forward(debt) / value
        out["cash_to_value"] = carry_forward(cash) / value
        out["sales_growth"][:, 252:] = ((sales[:, 252:] / sales[:, :-252] - 1) * 100).astype(
            np.float32
        )
        usual = np.maximum(_trailing_sum(news, NEWS_LONG) / NEWS_LONG, 0.05)
        out["news_burst"] = (_trailing_sum(news, NEWS_SHORT) / NEWS_SHORT / usual).astype(
            np.float32
        )

    for name, people in (("insider_buys", bought), ("insider_sells", sold)):
        daily = np.zeros(shape, dtype=np.float32)
        for (i, t), owners in people.items():
            daily[i, t] = len(owners)
        counted = _trailing_sum(daily, INSIDER_WINDOW)
        counted[:, newest + 1 :] = np.nan
        out[name] = counted

    born = empty()
    for obs in await sue_observations(engine, ciks):
        if (i := row.get(obs.symbol)) is not None and (
            out_at := session_of(obs.announced_at, days, ordinals)
        ) is not None:
            out["surprise"][i, out_at] = np.clip(obs.sue, -20, 20)
            born[i, out_at] = out_at
    out["surprise"] = carry_forward(out["surprise"])
    out["surprise_age"] = np.arange(shape[1], dtype=np.float32) - carry_forward(born)
    return out
