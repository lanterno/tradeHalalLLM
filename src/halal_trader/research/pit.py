"""Point-in-time eligibility for backtests: liquid then, and halal then.

At each month start the eligible set is the liquidity universe of that
date (data/universe.py) intersected with the newest halal screen on or
before it (compliance/history.py). Neither knows anything after the date.

What remains biased, and only partly measured:

* A company that has since delisted may not be mapped to its SEC filings, and
  is then never eligible. ``unmapped`` reports, per year, the share of the
  universe's companies in that position (ETFs and funds, which are never
  companies, are left out of both sides; compliance/delisted.py recovers what
  it can). It counts only names whose prices are stored, so it cannot see the
  next one.
* **Companies delisted from the autumn of 2022 to September 2026 are mostly
  missing altogether.** The stored names come from Alpaca's asset lists, and its
  inactive list no longer holds them: SPLK, ATVI, SGEN, TWTR, VMW, ABMD and
  others have no prices here at all. ``endings`` shows it: 79 to 139 stored names
  stop trading in each quarter of 2021 and of 2022 to September, then 1 to 8 a
  quarter. Larger companies go missing a little sooner (CTXS, September 2022).
  The same is true before the summer of 2018: bars are stored from January
  2016, and no stored name ends before the second quarter of 2018. So over
  those years a backtest never buys a company that was later taken over or
  failed, and its halal average leaves them out too. Which way that bends a
  result is not known, and it is not corrected. Alpaca still serves their
  prices when asked by name; a list of the names, and each one's last day
  (tickers are used again), is what is missing.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date

from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncEngine

from halal_trader.compliance.runner import UNMAPPED
from halal_trader.data.universe import month_starts, universe_at
from halal_trader.halal.strict import all_screens


@dataclass(frozen=True, slots=True)
class Firm:
    """What the screen knew about an eligible name on the day it screened it."""

    cik: int | None
    cap: float | None  # screen-date price x shares outstanding (spot, not the 36-month average)
    screened: date
    sic: str | None = None  # its SEC industry as that screen recorded it


@dataclass(frozen=True, slots=True)
class PitSchedule:
    eligible_from: dict[date, set[str]]
    universe: set[str]  # every name ever in the universe, for loading prices
    unmapped: dict[int, float]  # year -> mean share of the universe's companies with no CIK
    firms_from: dict[date, dict[str, Firm]] = field(default_factory=dict)  # eligible names only
    # first day of a quarter -> stored names that end in it
    endings: dict[date, int] = field(default_factory=dict)

    @property
    def missing_delistings(self) -> list[tuple[date, date]]:
        """The stretches with too few endings to believe, as the first months of their
        first and last quarters: see the module's second bias."""
        return thin_stretches(self.endings)

    @property
    def bias(self) -> str:
        """What a reader of any figure made on this schedule must be told."""
        said = (
            "Remaining bias: a delisted company with no SEC filings mapped is never eligible "
            "(share of the universe, by year: "
            + "  ".join(f"{y} {s:.0%}" for y, s in sorted(self.unmapped.items()))
            + ")"
        )
        if gone := self.missing_delistings:
            years: dict[int, int] = {}
            for q, n in self.endings.items():
                years[q.year] = years.get(q.year, 0) + n
            last = max(self.endings)
            part = "" if last.month == 10 else f" (to {_quarter_end(last)})"
            said += (
                ", and that share does not count the companies missing altogether: stored names "
                "that stopped trading, by year, "
                + "  ".join(f"{y} {n}" for y, n in sorted(years.items()))
                + part
                + ". From "
                + " and from ".join(f"{a:%B %Y} to {_quarter_end(b)}" for a, b in gone)
                + " takeovers and failures are left out of the test and of the average it is "
                "set against"
            )
            if gone[-1][1] == last:
                said += "; later months cannot be judged yet"
        return said + "."


# A quarter with under this share of a good quarter's endings has lost its delisted names.
THIN = 0.25
# A name is gone only once it has had no bar for this many whole months before the newest
# stored one: units and rights often go a month or two without a trade.
QUIET_MONTHS = 3


def _quarter_end(first: date) -> str:
    return f"{first.replace(month=first.month + 2):%B %Y}"


def _next_quarter(first: date) -> date:
    return date(first.year + (first.month == 10), (first.month + 2) % 12 + 1, 1)


def thin_stretches(endings: dict[date, int]) -> list[tuple[date, date]]:
    """Runs of quarters under ``THIN`` of a good one, each as (first, last). The measure is
    the count that a quarter of all the quarters reach, so a hole may grow past half of
    the record and still be seen."""
    if not endings:
        return []
    good = sorted(endings.values(), reverse=True)[(len(endings) - 1) // 4]
    out: list[tuple[date, date]] = []
    for q, n in sorted(endings.items()):
        if n >= THIN * good:
            continue
        if out and _next_quarter(out[-1][1]) == q:
            out[-1] = (out[-1][0], q)
        else:
            out.append((q, q))
    return out


async def endings(engine: AsyncEngine) -> dict[date, int]:
    """How many stored names have their last monthly bar in each quarter, over all that is
    stored. The count stops at the last quarter that ended ``QUIET_MONTHS`` before the
    newest stored month: after it a name may only not have traded lately."""
    async with engine.connect() as conn:
        rows = await conn.execute(
            text(
                "SELECT last, count(*) AS n, min(first) AS first FROM "
                "(SELECT max(month) AS last, min(month) AS first FROM monthly_bars "
                "GROUP BY symbol) x GROUP BY 1"
            )
        )
        found = rows.all()
    if not found:
        return {}
    counted = {r.last: int(r.n) for r in found}
    out: dict[date, int] = {}
    newest = max(counted)
    judged = newest.year * 12 + newest.month - QUIET_MONTHS
    quarter = min(r.first for r in found)  # not the first ending: none before it is a hole too
    quarter = quarter.replace(month=(quarter.month - 1) // 3 * 3 + 1, day=1)
    while quarter.year * 12 + quarter.month + 2 <= judged:
        after = _next_quarter(quarter)
        # A quarter in which nothing ended is the loudest answer, so it is not left out.
        out[quarter] = sum(n for month, n in counted.items() if quarter <= month < after)
        quarter = after
    return out


@dataclass(slots=True)
class _Screen:
    halal: dict[str, Firm] = field(default_factory=dict)
    unmapped: set[str] = field(default_factory=set)


async def _screens(engine: AsyncEngine) -> dict[date, _Screen]:
    out: dict[date, _Screen] = {}
    for as_of, rows in (await all_screens(engine)).items():
        screen = out[as_of] = _Screen()
        for r in rows:
            if r.verdict == "halal":
                cap = r.price * r.shares if r.price is not None and r.shares is not None else None
                screen.halal[r.symbol] = Firm(r.cik, cap, as_of, r.sic_description)
            if r.sic_description == UNMAPPED:
                screen.unmapped.add(r.symbol)
    return out


async def pit_schedule(engine: AsyncEngine, *, start: date, end: date, top_n: int) -> PitSchedule:
    from halal_trader.compliance.delisted import fund_symbols

    screens = await _screens(engine)
    funds = await fund_symbols(engine)
    dates = sorted(screens)
    eligible_from: dict[date, set[str]] = {}
    firms_from: dict[date, dict[str, Firm]] = {}
    universe: set[str] = set()
    shares: dict[int, list[float]] = {}
    for month in month_starts(start, end):
        members = set(await universe_at(engine, month, top_n=top_n))
        universe |= members
        known = [d for d in dates if d <= month]
        if not known or not members:
            eligible_from[month] = set()
            continue
        screen = screens[known[-1]]
        eligible_from[month] = members & screen.halal.keys()
        firms_from[month] = {s: screen.halal[s] for s in eligible_from[month]}
        companies = members - funds
        if companies:
            share = len(companies & screen.unmapped) / len(companies)
            shares.setdefault(month.year, []).append(share)
    return PitSchedule(
        eligible_from=eligible_from,
        universe=universe,
        unmapped={y: sum(v) / len(v) for y, v in shares.items()},
        firms_from=firms_from,
        endings=await endings(engine),
    )
