"""The readings' record: each stance scored against what then happened.

A deep dive, and a note that changed the stance, say how a stock looks likely to
do against the average halal stock. Three, six and twelve months after the
session it was written on, the stock's return is set against the average halal
stock's: the equal-weight mean return of every name the screen of that day held
halal, both from the stored closes adjusted for splits and dividends. A stance
is right when the difference is on its side: ahead above the average, behind
below it, well ahead or well behind by more than ``BAND``, level within it.

Nothing is stored: the record is worked out from ``stock_readings`` and
``daily_bars`` each time it is read, so it always uses the newest bars.
"""

from __future__ import annotations

import calendar
from datetime import date, datetime, timedelta
from typing import Any, Final

from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncEngine

from halal_trader.core.repair import Repair, repair
from halal_trader.halal import strict
from halal_trader.market_hours import MARKET_TZ
from halal_trader.portfolio.stock_reading import STANCES

CHECKS: Final = (3, 6, 12)
# How far from the average still counts as level, and how far well ahead or
# behind must be, by months since the reading.
BAND: Final[dict[int, float]] = {3: 0.03, 6: 0.04, 12: 0.05}
# The newest bar on or before a check's date must be this close to it.
NEAR: Final = timedelta(days=7)
SHOWN: Final = 10
AGAINST: Final = "the average halal stock: every name the screen held halal that day, equally"


def months_after(day: date, months: int) -> date:
    m = day.month - 1 + months
    year, month = day.year + m // 12, m % 12 + 1
    return date(year, month, min(day.day, calendar.monthrange(year, month)[1]))


def right(stance: str, relative: float, months: int) -> bool | None:
    band = BAND[months]
    return {
        "well_ahead": relative > band,
        "ahead": relative > 0,
        "level": abs(relative) <= band,
        "behind": relative < 0,
        "well_behind": relative < -band,
    }.get(stance)


class _Bars:
    """Closes and halal averages, each read once per record."""

    def __init__(self, engine: AsyncEngine) -> None:
        self._engine = engine
        self._closes: dict[tuple[str, date], tuple[date, float] | None] = {}
        self._averages: dict[tuple[date, date], tuple[float, int] | None] = {}
        self.newest: date | None = None

    async def open(self) -> None:
        async with self._engine.connect() as conn:
            self.newest = (
                await conn.execute(text("SELECT max(day) FROM daily_bars WHERE adjustment = 'all'"))
            ).scalar()

    async def close(self, symbol: str, on_or_before: date) -> tuple[date, float] | None:
        key = (symbol, on_or_before)
        if key not in self._closes:
            async with self._engine.connect() as conn:
                row = (
                    await conn.execute(
                        text(
                            "SELECT day, close FROM daily_bars WHERE symbol = :s "
                            "AND adjustment = 'all' AND day <= :d AND close > 0 "
                            "ORDER BY day DESC LIMIT 1"
                        ),
                        {"s": symbol, "d": on_or_before},
                    )
                ).first()
            found = None if row is None or on_or_before - row.day > NEAR else (row.day, row.close)
            self._closes[key] = found
        return self._closes[key]

    async def average(self, start: date, end: date) -> tuple[float, int] | None:
        """The mean return from ``start`` to ``end`` of the names halal on ``start``."""
        key = (start, end)
        if key not in self._averages:
            as_of = await strict.newest_screen(self._engine, on_or_before=start)
            found = None
            if as_of is not None:
                async with self._engine.connect() as conn:
                    row = (
                        await conn.execute(
                            text(
                                "SELECT avg(b.close / a.close - 1) AS mean, count(*) AS n "
                                "FROM halal_screen_current h "
                                "JOIN daily_bars a ON a.symbol = h.symbol "
                                "AND a.adjustment = 'all' AND a.day = :start "
                                "JOIN daily_bars b ON b.symbol = h.symbol "
                                "AND b.adjustment = 'all' AND b.day = :end "
                                "WHERE h.as_of = :as_of AND h.verdict = 'halal' AND a.close > 0"
                            ),
                            {"as_of": as_of, "start": start, "end": end},
                        )
                    ).one()
                if row.n:
                    found = (float(row.mean), int(row.n))
            self._averages[key] = found
        return self._averages[key]


async def _scored(bars: _Bars, reading: dict[str, Any], today: date) -> dict[str, Any]:
    basis = reading["basis"] or {}
    written = reading["written_at"].astimezone(MARKET_TZ).date()
    session = date.fromisoformat(basis["session"]) if basis.get("session") else written
    start = await bars.close(reading["symbol"], session)
    checks = []
    for months in CHECKS:
        on = months_after(start[0] if start else session, months)
        check: dict[str, Any] = {"months": months, "on": on.isoformat(), "pending": True}
        if start is not None and on <= today and bars.newest is not None and bars.newest >= on:
            end = await bars.close(reading["symbol"], on)
            average = await bars.average(start[0], end[0]) if end else None
            if end is not None and average is not None:
                stock = end[1] / start[1] - 1
                relative = stock - average[0]
                check |= {
                    "pending": False,
                    "stock": round(stock, 4),
                    "average": round(average[0], 4),
                    "names": average[1],
                    "relative": round(relative, 4),
                    "right": right(reading["stance"], relative, months),
                }
        checks.append(check)
    return {
        "symbol": reading["symbol"],
        "written_at": reading["written_at"].isoformat(),
        "layer": reading["layer"],
        "stance": reading["stance"],
        "stance_label": STANCES.get(reading["stance"], reading["stance"]),
        "session": start[0].isoformat() if start else None,
        "checks": checks,
    }


async def scored_readings(engine: AsyncEngine) -> list[dict[str, Any]]:
    """Every reading the record counts: deep dives, and notes that changed the stance."""
    async with engine.connect() as conn:
        rows = (
            (
                await conn.execute(
                    text(
                        "SELECT id, symbol, layer, written_at, stance, basis FROM stock_readings "
                        "WHERE stance IS NOT NULL AND (layer = 'deep' OR "
                        "(layer = 'note' AND (basis->>'revised')::boolean)) "
                        "ORDER BY written_at"
                    )
                )
            )
            .mappings()
            .all()
        )
    return [dict(r) for r in rows]


def _totals(readings: list[dict[str, Any]]) -> list[dict[str, Any]]:
    out = []
    for months in CHECKS:
        done = [
            c for r in readings for c in r["checks"] if c["months"] == months and not c["pending"]
        ]
        right_ = sum(1 for c in done if c["right"])
        out.append({"months": months, "checked": len(done), "right": right_})
    return out


async def record(
    engine: AsyncEngine, symbol: str, *, today: date, mark: Repair | None = None
) -> dict[str, Any]:
    """This stock's scored readings, newest first, and how all readings have done
    (``sides``: those written before and after the repair of the inputs, once its
    day is set, and ``repair`` its words; core/repair.py). The answer is the only
    place that shows the sides: no page of the dashboard shows this record."""
    mark = mark or repair()
    bars = _Bars(engine)
    await bars.open()
    every = [await _scored(bars, r, today) for r in await scored_readings(engine)]
    mine = [r for r in every if r["symbol"] == symbol][::-1][:SHOWN]
    pending = [c["on"] for r in every for c in r["checks"] if c["pending"]]
    return {
        "against": AGAINST,
        "readings": len(every),
        "this_stock": mine,
        "all": _totals(every),
        "sides": {
            side: _totals(rows)
            for side, rows in mark.split(
                every,
                lambda r: datetime.fromisoformat(r["written_at"]).astimezone(MARKET_TZ).date(),
            ).items()
        },
        "repair": mark.view("readings"),
        "next_check": min(pending) if pending else None,
    }
