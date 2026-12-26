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
* **Companies delisted since July 2022 are mostly missing altogether.** The
  stored names come from Alpaca's asset lists, and its inactive list stopped
  keeping them: SPLK, ATVI, SGEN, TWTR, VMW, ABMD and others have no prices
  here at all. ``endings`` shows it: hundreds of stored names stop trading in
  each year to 2022, then a dozen a year. So from 2022 on a backtest never buys
  a company that was later taken over or failed, and its halal average leaves
  them out too. Which way that bends a result is not known, and it is not
  corrected. Alpaca still serves their prices when asked by name; a list of the
  names, and each one's last day (tickers are used again), is what is missing.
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
    endings: dict[int, int] = field(default_factory=dict)  # year -> stored names that end in it

    @property
    def missing_delistings(self) -> list[int]:
        """The years with too few endings to believe: see the module's second bias."""
        return thin_years(self.endings)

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
            said += (
                ", and that share does not count the companies missing altogether: stored names "
                "that stopped trading, by year, "
                + "  ".join(f"{y} {n}" for y, n in sorted(self.endings.items()))
                + f". In {', '.join(str(y) for y in gone)} takeovers and failures are left out "
                "of the test and of the average it is set against"
            )
        return said + "."


# A year with under this share of the usual year's endings has lost its delisted names.
THIN = 0.25


def thin_years(endings: dict[int, int]) -> list[int]:
    if not endings:
        return []
    usual = sorted(endings.values(), reverse=True)[: max(1, len(endings) // 2)]
    return [y for y, n in sorted(endings.items()) if n < THIN * usual[-1]]


async def endings(engine: AsyncEngine) -> dict[int, int]:
    """How many stored names have their last monthly bar in each year, over all that is
    stored. The newest year is left out: its names still trade."""
    async with engine.connect() as conn:
        rows = await conn.execute(
            text(
                "SELECT extract(year FROM last)::int AS y, count(*) AS n FROM "
                "(SELECT max(month) AS last FROM monthly_bars GROUP BY symbol) x GROUP BY 1"
            )
        )
        counted = {int(r.y): int(r.n) for r in rows}
    # A year in which nothing ended is the loudest answer, so it is not left out.
    return {y: counted.get(y, 0) for y in range(min(counted), max(counted))} if counted else {}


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
