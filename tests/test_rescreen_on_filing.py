"""A core holding's new report brings the weekly screen forward."""

from __future__ import annotations

import json
from datetime import UTC, date, datetime
from typing import Any

from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncEngine

from halal_trader.research.daily import _holdings_reported

SCREENED = date(2026, 10, 2)
SCREENED_AT = datetime(2026, 10, 3, 0, 30, tzinfo=UTC)  # the evening run of 10-02


class FakeSec:
    def __init__(
        self, filings: dict[int, list[tuple[str, str]]], *, data: tuple[str, ...] = ()
    ) -> None:
        self.filings = filings
        self.data = data  # days whose filings carry accounts as data
        self.asked: list[int] = []

    async def submissions(self, cik: int) -> dict[str, Any]:
        self.asked.append(cik)
        rows = self.filings.get(cik, [])
        return {
            "filings": {
                "recent": {
                    "form": [f for f, _ in rows],
                    "filingDate": [d for _, d in rows],
                    "acceptanceDateTime": [f"{d}T16:05:00.000Z" for _, d in rows],
                    "isXBRL": [int(d in self.data) for _, d in rows],
                    "accessionNumber": [f"{cik}-{i}" for i in range(len(rows))],
                }
            }
        }


async def _seed(engine: AsyncEngine) -> None:
    async with engine.begin() as conn:
        await conn.execute(
            text(
                "INSERT INTO halal_screen_results (as_of, symbol, cik, sic_description, verdict, "
                "reasons, metrics, method, screened_at) VALUES (:a, :s, :c, '', 'halal', '[]', "
                "'{}', 'test', now())"
            ),
            [
                {"a": SCREENED, "s": s, "c": c}
                for s, c in (("HELD", 1), ("OLDQ", 2), ("NOTHELD", 3))
            ],
        )
        await conn.execute(
            text(
                "INSERT INTO forward_books (name, strategy, params, created_at) "
                "VALUES ('core', 'core-strict-cap', '{}', now())"
            )
        )
        await conn.execute(
            text(
                "INSERT INTO forward_book_days (book, day, nav, day_return, turnover, weights, "
                "rebalance_next, recorded_at) VALUES ('core', :d, 1.0, 0, 0, CAST(:w AS JSONB), "
                "false, now())"
            ),
            {"d": SCREENED, "w": json.dumps({"HELD": 0.5, "OLDQ": 0.5})},
        )


async def test_only_holdings_reporting_since_the_screen_count(engine: AsyncEngine) -> None:
    await _seed(engine)
    sec = FakeSec(
        {
            1: [("10-Q", "2026-10-04")],  # held, filed after the screen
            2: [("10-Q", "2026-08-01"), ("8-K", "2026-10-04")],  # held, nothing new that matters
            3: [("10-K", "2026-10-04")],  # filed, but not held
        }
    )

    assert await _holdings_reported(engine, sec, SCREENED_AT) == ["HELD"]
    assert sorted(sec.asked) == [1, 2]  # only the holdings are fetched


async def test_nothing_held_asks_sec_nothing(engine: AsyncEngine) -> None:
    sec = FakeSec({})
    assert await _holdings_reported(engine, sec, SCREENED_AT) == []
    assert sec.asked == []


async def test_amended_and_foreign_reports_count_too(engine: AsyncEngine) -> None:
    await _seed(engine)
    sec = FakeSec({1: [("10-Q/A", "2026-10-04")], 2: [("20-F", "2026-10-05")]})

    assert await _holdings_reported(engine, sec, SCREENED_AT) == ["HELD", "OLDQ"]


async def test_a_report_the_screen_already_read_does_not_bring_the_next_one_forward(
    engine: AsyncEngine,
) -> None:
    """Accepted at 16:05 UTC on the screen's own day, before the evening run: the
    screen read it. A date-based window re-triggered on it the next evening."""
    await _seed(engine)
    sec = FakeSec({1: [("10-Q", "2026-10-02")], 2: [("6-K", "2026-10-03")]}, data=("2026-10-03",))

    assert await _holdings_reported(engine, sec, SCREENED_AT) == ["OLDQ"]


async def test_a_foreign_companys_notices_do_not_bring_the_screen_forward(
    engine: AsyncEngine,
) -> None:
    """AstraZeneca filed 106 6-Ks in a year; one carried its half-year accounts."""
    await _seed(engine)
    notices = [("6-K", "2026-10-04"), ("6-K", "2026-10-05"), ("6-K/A", "2026-10-06")]
    assert await _holdings_reported(engine, FakeSec({1: notices}), SCREENED_AT) == []
    sec = FakeSec({1: notices}, data=("2026-10-05",))
    assert await _holdings_reported(engine, sec, SCREENED_AT) == ["HELD"]


async def test_a_held_second_share_class_counts_through_its_company(
    engine: AsyncEngine,
) -> None:
    """The core holds GOOGL; the company's filings are covered under GOOG (more screens)."""
    async with engine.begin() as conn:
        await conn.execute(
            text(
                "INSERT INTO halal_screen_results (as_of, symbol, cik, sic_description, verdict, "
                "reasons, metrics, method, screened_at) VALUES (:a, :s, 7, '', 'halal', '[]', "
                "'{}', 'test', now())"
            ),
            [
                {"a": d, "s": s}
                for s, days in (("GOOG", (date(2026, 9, 30), SCREENED)), ("GOOGL", (SCREENED,)))
                for d in days
            ],
        )
        await conn.execute(
            text(
                "INSERT INTO forward_books (name, strategy, params, created_at) "
                "VALUES ('core', 'core-strict-cap', '{}', now())"
            )
        )
        await conn.execute(
            text(
                "INSERT INTO forward_book_days (book, day, nav, day_return, turnover, weights, "
                "rebalance_next, recorded_at) VALUES ('core', :d, 1.0, 0, 0, CAST(:w AS JSONB), "
                "false, now())"
            ),
            {"d": SCREENED, "w": json.dumps({"GOOGL": 1.0})},
        )
    sec = FakeSec({7: [("10-Q", "2026-10-04")]})

    assert await _holdings_reported(engine, sec, SCREENED_AT) == ["GOOGL"]
    assert sec.asked == [7]
    async with engine.connect() as conn:  # recorded under the company's covered symbol
        symbols = (
            (await conn.execute(text("SELECT DISTINCT symbol FROM events WHERE source = 'sec'")))
            .scalars()
            .all()
        )
    assert symbols == ["GOOG"]
