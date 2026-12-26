"""What was known about each stock on each day, beside its prices.

Every array has the price panel's shape (agent/panel.py) and the same rule: the
value on day ``t`` uses only what was public by ``t``'s close. News and filings
after 16:00 New York belong to the next session. A trade on it is made at the
next open.

Known limits, so nobody reads more into a result than it holds: the accounts come
from the halal screen, quarterly before October 2026; insider trades stop at the
newest file the SEC has published, and are missing (not zero) after it. Its files come
a quarter at a time, after the quarter: so no insider field ever speaks of tonight.

A figure that has gone stale is missing too, never carried on: sales growth without a
figure from about a year before, a surprise once a newer report is out.
"""

from __future__ import annotations

from collections import defaultdict
from datetime import date, datetime, time
from typing import Final

import numpy as np
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncEngine

from halal_trader.agent.panel import Floats, Panel
from halal_trader.events.history import covered_companies
from halal_trader.events.publishers import BENZINGA_TO, FISCAL, FISCAL_FROM, load_names
from halal_trader.events.sue import sue_observations
from halal_trader.halal.strict import all_screens
from halal_trader.market_hours import MARKET_TZ

CLOSE: Final = time(16, 0)
INSIDER_WINDOW: Final = 60  # sessions
NEWS_SHORT: Final = 5
NEWS_LONG: Final = 60
NEWS_LEAST: Final = 20  # sessions of a feed before its usual pace can be told
YEAR: Final = 252
ACCOUNTS_GOOD_FOR: Final = 100  # sessions: a quarterly screen, and one missed
# A year's sales do not fall this far from one screen to a later one. Where they seem to, a
# filing gave one quarter's sales the dates of a whole year (Comfort Systems, 2026).
A_QUARTER_NOT_A_YEAR: Final = 0.4
SURPRISE_GOOD_FOR: Final = 80  # sessions: a quarter, and time for a late report
# Results this many sessions after a surprise are the next quarter's. Fewer, and they are a
# second filing on the same one (a sales update, a presentation).
NEXT_QUARTER: Final = 30
_NOT_TONIGHT: Final = (
    "the SEC publishes these after each quarter's end, so they can be tested on the past but "
    "are missing for the newest months and rank nothing tonight"
)

# name -> what it means, in the words an idea's author is given.
EXTRAS: Final[dict[str, str]] = {
    "surprise": "its last quarter's earnings against a year before, in its usual swings; missing "
    "once a newer report is out or 80 sessions have passed. In past years it is dated to the press "
    "release; tonight's comes with the quarterly report, often days after that",
    "surprise_age": "sessions since those earnings were published",
    "insider_buys": "different insiders who bought its shares with their own money, 60 sessions; "
    + _NOT_TONIGHT,
    "insider_sells": "different insiders who sold its shares, by a plan set beforehand or not, 60 "
    "sessions; " + _NOT_TONIGHT,
    "news_burst": "headlines naming it a day over 5 sessions, against its own 60-session average",
    "size": "market value, log10 of dollars",
    "sales_to_value": "a year's sales over market value",
    "debt_to_value": "interest-bearing debt over market value",
    "cash_to_value": "cash and securities over market value",
    "sales_growth": "a year's sales against the figure known a year earlier, %; missing where the "
    "screen holds no figure from about then",
}


def session_of(when: datetime, days: list[date], ordinals: np.ndarray) -> int | None:
    """The first session whose close comes after ``when``; None past the last one."""
    local = when.astimezone(MARKET_TZ)
    at = local.date().toordinal() + (local.time() >= CLOSE)
    i = int(np.searchsorted(ordinals, at))
    return i if i < len(days) else None


def carry_forward(x: Floats) -> Floats:
    """Each gap filled with the last value before it."""
    at = np.where(np.isnan(x), 0, np.arange(x.shape[1]))
    np.maximum.accumulate(at, axis=1, out=at)
    return np.take_along_axis(x, at, axis=1)


def known_since(x: Floats) -> Floats:
    """For each place, the column its carried-forward value was entered in; NaN before any."""
    columns = np.arange(x.shape[1], dtype=np.float32)
    return carry_forward(np.where(np.isnan(x), np.nan, columns).astype(np.float32))


def whole_years(sales: Floats) -> Floats:
    """``sales`` without the figures too small to be a year's, beside the last good one of the
    year before: missing, since the true figure is not on file here."""
    out = sales.copy()
    for i, t in np.argwhere(np.isfinite(sales)):
        before = out[i, max(0, t - YEAR) : t]
        known = before[np.isfinite(before)]
        if len(known) and sales[i, t] < A_QUARTER_NOT_A_YEAR * known[-1]:
            out[i, t] = np.nan
    return out


def fresh(x: Floats) -> Floats:
    """Carried forward for ``ACCOUNTS_GOOD_FOR`` sessions, and missing after."""
    age = np.arange(x.shape[1]) - known_since(x)
    with np.errstate(invalid="ignore"):
        return np.where(age <= ACCOUNTS_GOOD_FOR, carry_forward(x), np.nan).astype(np.float32)


def on_the_year(sales: Floats) -> Floats:
    """Growth of a figure entered on the days it was read, in %, where both it and the one a
    year before were then at most ``ACCOUNTS_GOOD_FOR`` sessions old. A company that was off
    the screen for years would otherwise be measured against the last time it was on it."""
    held = fresh(sales)
    held = np.where(held > 0, held, np.nan)
    out = np.full_like(sales, np.nan)
    with np.errstate(all="ignore"):
        out[:, YEAR:] = (held[:, YEAR:] / held[:, :-YEAR] - 1) * 100
    return out


def still_good(value: Floats, age: Floats, since_results: Floats) -> Floats:
    """A surprise of ``age`` sessions, missing once it is old or a newer report is out."""
    with np.errstate(invalid="ignore"):
        gone = (age > SURPRISE_GOOD_FOR) | (age - since_results > NEXT_QUARTER)
    return np.where(gone, np.nan, value).astype(np.float32)


def people_in_window(
    seen: dict[tuple[int, int], set[str]], shape: tuple[int, int], window: int
) -> Floats:
    """How many different people acted in the ``window`` sessions to each day; one who sold on
    ten days is one. ``seen``: (row, column) -> who."""
    days: dict[tuple[int, str], list[int]] = defaultdict(list)
    for (i, t), people in seen.items():
        for who in people:
            days[i, who].append(t)
    change = np.zeros((shape[0], shape[1] + 1), dtype=np.float32)
    for (i, _), on in days.items():
        until = -1  # the first column this person no longer counts in
        for t in sorted(on):
            start = max(t, until)
            until = min(t + window, shape[1])
            change[i, start] += 1
            change[i, until] -= 1
    out: Floats = np.cumsum(change, axis=1)[:, :-1].astype(np.float32)
    out[:, : window - 1] = np.nan
    return out


def burst(feeds: list[tuple[Floats, int, int]]) -> Floats:
    """Each stock's headlines a day over ``NEWS_SHORT`` sessions against its usual number, by one
    publisher at a time: two that overlap, or one that takes over from another, would read as
    a burst of news for every stock at once. ``feeds``: (headlines, first column, last column),
    in order; each speaks from the end of the one before it, once it has ``NEWS_LEAST``
    sessions, and until its last column."""
    out = np.full_like(feeds[0][0], np.nan)
    begin = 0
    for news, first, last in feeds:
        own = np.zeros_like(news, dtype=np.float64)
        own[:, first:] = news[:, first:]
        total = np.cumsum(own, axis=1)

        def of_the_last(n: int, total: np.ndarray = total) -> np.ndarray:
            summed = total.copy()
            summed[:, n:] -= total[:, :-n]
            return summed

        lived = np.arange(1, news.shape[1] + 1) - first
        usual = of_the_last(NEWS_LONG) / np.clip(lived, 1, NEWS_LONG)
        short = of_the_last(NEWS_SHORT)
        # A feed that has sent nothing about anyone for a week is off, not quiet.
        speaks = (lived >= NEWS_LEAST) & (short.sum(axis=0) > 0)
        columns = np.arange(news.shape[1])
        speaks &= (columns >= begin) & (columns <= last)
        now = short / NEWS_SHORT / np.maximum(usual, 0.05)
        out[:, speaks] = now[:, speaks]
        begin = last + 1
    return out.astype(np.float32)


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
    holders: dict[int, set[int]] = defaultdict(set)  # its SEC number -> its rows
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
                    holders[int(r.cik)].add(i)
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
                "WHERE kind IN ('insider_buy', 'insider_sell') AND symbol = ANY(:s)"
            ),
            {"s": panel.symbols},
        ):
            if (when := session_of(r.published_at, days, ordinals)) is None:
                continue
            newest = max(newest, when)
            (bought if r.kind == "insider_buy" else sold)[row[r.symbol], when].add(str(r.owner))

        benzinga, fiscal = (np.zeros(shape, dtype=np.float32) for _ in range(2))
        for r in await conn.execute(
            text(
                "SELECT symbol, "
                "((published_at AT TIME ZONE 'America/New_York') + interval '8 hours')::date AS d, "
                "count(*) AS n FROM events WHERE kind = 'news' AND source = 'alpaca' "
                "AND symbol = ANY(:s) AND (published_at < :f "
                "OR payload->>'publisher' IS DISTINCT FROM :p) GROUP BY 1, 2"
            ),
            {"s": panel.symbols, "f": _start(FISCAL_FROM), "p": FISCAL},
        ):
            t = int(np.searchsorted(ordinals, r.d.toordinal()))
            if t < len(days):
                benzinga[row[r.symbol], t] += r.n
        names = await load_names(engine)
        for r in await conn.execute(
            text(
                "SELECT symbol, "
                "((published_at AT TIME ZONE 'America/New_York') + interval '8 hours')::date AS d, "
                "payload->>'headline' AS headline, payload->>'summary' AS summary FROM events "
                "WHERE kind = 'news' AND source = 'alpaca' AND symbol = ANY(:s) "
                "AND published_at >= :f AND payload->>'publisher' = :p"
            ),
            {"s": panel.symbols, "f": _start(FISCAL_FROM), "p": FISCAL},
        ):
            t = int(np.searchsorted(ordinals, r.d.toordinal()))
            if t < len(days) and names.about(r.symbol, r.headline, r.summary):
                fiscal[row[r.symbol], t] += 1
        # An article on a company with two share classes is often filed under one of them.
        for own in holders.values():
            if len(own) > 1:
                for headlines in (benzinga, fiscal):
                    headlines[list(own)] = headlines[list(own)].max(axis=0)

    with np.errstate(all="ignore"):
        sales = whole_years(sales)
        out["sales_growth"] = on_the_year(sales)
        value, sales = carry_forward(value), fresh(sales)
        out["size"] = np.log10(value).astype(np.float32)
        out["sales_to_value"] = sales / value
        out["debt_to_value"] = carry_forward(debt) / value
        out["cash_to_value"] = carry_forward(cash) / value

    out["news_burst"] = burst(
        [
            (benzinga, 0, int(np.searchsorted(ordinals, BENZINGA_TO.toordinal(), "right")) - 1),
            (fiscal, int(np.searchsorted(ordinals, FISCAL_FROM.toordinal())), len(days)),
        ]
    )

    for name, people in (("insider_buys", bought), ("insider_sells", sold)):
        out[name] = people_in_window(people, shape, INSIDER_WINDOW)
        out[name][:, newest + 1 :] = np.nan

    # A company's filings, and so the times of its releases, are under one of its tickers;
    # every share class has its surprise.
    stored_under = await covered_companies(engine)
    companies = {
        cik: stored_under.get(cik, panel.symbols[min(own)]) for cik, own in holders.items()
    }
    entered = empty()
    for obs in await sue_observations(engine, companies):
        out_at = session_of(obs.announced_at, days, ordinals)
        if out_at is not None:
            for i in holders[obs.cik]:
                entered[i, out_at] = np.clip(obs.sue, -20, 20)
    age = np.arange(shape[1], dtype=np.float32) - known_since(entered)
    since_results = panel.feature("days_since_results")
    out["surprise"] = still_good(carry_forward(entered), age, since_results)
    out["surprise_age"] = still_good(age, age, since_results)
    return out


def _start(day: date) -> datetime:
    return datetime.combine(day, time(), MARKET_TZ)
