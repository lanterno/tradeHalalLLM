"""The halal grade: by how much a halal company passes, A+ to C."""

from __future__ import annotations

import json
from datetime import UTC, date, datetime

import pytest
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncEngine

from halal_trader.compliance.aaoifi import grade
from halal_trader.halal import strict

TODAY = date(2026, 12, 18)


def _m(debt: float = 0.0, cash: float = 0.0, recv: float = 0.0, impure: float = 0.0) -> dict:
    return {
        "debt_ratio": debt,
        "cash_ratio": cash,
        "receivables_ratio": recv,
        "impure_income_ratio": impure,
    }


@pytest.mark.parametrize(
    ("debt", "letter"),
    [
        (0.0, "A+"),
        (0.059, "A+"),  # 19.7% of the 30% limit
        (0.06, "A"),  # 20%: the next grade starts at the line
        (0.104, "A"),
        (0.105, "B+"),
        (0.149, "B+"),
        (0.15, "B"),
        (0.195, "C+"),
        (0.24, "C"),
        (0.2999, "C"),  # still under the limit: the lowest halal grade
    ],
)
def test_the_grade_is_the_tightest_ratios_share_of_its_limit(debt: float, letter: str) -> None:
    graded = grade("halal", _m(debt=debt))
    assert graded is not None and graded.letter == letter
    if debt:
        assert graded.tightest == "debt_ratio"


def test_the_tightest_ratio_decides_whichever_it_is() -> None:
    # Debt at a tenth of its limit, interest income at 70% of its 5%: C+.
    graded = grade("halal", _m(debt=0.03, impure=0.035))
    assert graded is not None
    assert (graded.letter, graded.tightest) == ("C+", "impure_income_ratio")
    assert graded.use == pytest.approx(0.7)
    assert grade("halal", _m(recv=0.25)).letter == "B"  # 51% of 49%


def test_only_a_measured_halal_verdict_is_graded() -> None:
    assert grade("not_halal", _m()) is None
    assert grade("doubtful", _m()) is None
    assert grade("halal", None) is None
    assert grade("halal", {**_m(), "cash_ratio": None}) is None


async def test_every_screen_row_carries_its_grade(engine: AsyncEngine) -> None:
    async with engine.begin() as conn:
        for symbol, verdict, metrics in (
            ("AAPL", "halal", _m(debt=0.01, cash=0.02, recv=0.03, impure=0.001)),
            ("MU", "halal", _m(debt=0.25)),
            ("JPM", "not_halal", _m(debt=0.9)),
        ):
            await conn.execute(
                text(
                    "INSERT INTO halal_screen_results (as_of, symbol, cik, sic_description, "
                    "verdict, reasons, metrics, method, screened_at) VALUES (:a, :s, 7, '', "
                    ":v, '[]'::jsonb, CAST(:m AS JSONB), 'test', :t)"
                ),
                {
                    "a": TODAY,
                    "s": symbol,
                    "v": verdict,
                    "m": json.dumps(metrics),
                    "t": datetime.now(UTC),
                },
            )
    rows = {r.symbol: r.grade for r in await strict.screen_rows(engine, TODAY)}
    assert rows == {"AAPL": "A+", "JPM": None, "MU": "C"}
