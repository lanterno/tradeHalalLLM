"""Whether our rule or the company changed (find/because.py), and what Find carries of it."""

from __future__ import annotations

import json
from datetime import date, datetime
from pathlib import Path
from typing import Any

import pytest
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncEngine

from halal_trader.compliance.aaoifi import BUSINESS, Fundamentals, screen
from halal_trader.compliance.foreign import FOREIGN_HELD_BACK
from halal_trader.compliance.index_veto import UNVERIFIED
from halal_trader.find import table
from halal_trader.find.because import Stored, word
from halal_trader.find.shelf import Shelf
from halal_trader.market_hours import MARKET_TZ

# What the phone's tests may read too: this server's own answer to the rows below.
SAMPLE = Path(__file__).parent / "fixtures" / "find-because.json"


def stored(
    method: str, reason: str | None = None, *, verdict: str = "", cap: float | None = 1e10, **m: Any
) -> Stored:
    ratios = {
        "debt_ratio": 0.1,
        "cash_ratio": 0.05,
        "receivables_ratio": 0.0,
        "impure_income_ratio": 0.01,
    }
    return Stored(
        verdict or ("not_halal" if reason else "halal"),
        [reason] if reason else [],
        method,
        {"market_cap": cap, **ratios, **m},
    )


DEBT = "interest-bearing debt / market cap 30.0% >= 30%"
INTEREST = "interest income / revenue 20.7% >= 5%"
FUND = "excluded by HLAL's Shariah index (holdings filed 2026-12-22) although within its size range"

# The screens of December 2026 as they were stored: symbol, its two sides, why.
DECEMBER = [
    (
        "HAL",
        stored("v17", DEBT, cap=24768186537.36, debt_ratio=0.30002196522507524),
        stored("v18", cap=24783387778.24, debt_ratio=0.29983794251585216),
        "company",
    ),
    (
        "OVV",
        stored("v17", DEBT, cap=12392743241.76, debt_ratio=0.3000142847688191),
        stored("v18", cap=12396519679.40, debt_ratio=0.2999228893394979),
        "company",
    ),
    (
        "OVV",
        stored("v16", cap=12392743241.76, debt_ratio=0.2911381224975523),
        stored("v17", DEBT, cap=12392743241.76, debt_ratio=0.3000142847688191),
        "rule",
    ),
    (
        "MDGL",
        stored("v16", INTEREST, impure_income_ratio=0.20742451410901944),
        stored("v17", impure_income_ratio=0.03898568764914133),
        "rule",
    ),
    (
        "LECO",
        stored("v16"),
        stored("v17", f"{UNVERIFIED}partly defence: it builds machines", verdict="doubtful"),
        "rule",
    ),
    ("LULU", stored("v15"), stored("v16", FUND), "either"),
    (
        "TECH",
        stored("v14"),
        stored("v14", "not computable: industry code", verdict="doubtful", cap=None),
        None,
    ),
]


@pytest.mark.parametrize(("symbol", "older", "newer", "why"), DECEMBER)
def test_december_as_it_was(symbol: str, older: Stored, newer: Stored, why: str | None) -> None:
    assert word(older, newer, filed=False) == why, symbol


OVER = stored("v2", DEBT, debt_ratio=0.3)


@pytest.mark.parametrize(
    ("older", "newer", "filed", "why"),
    [
        # A report came too: it may be that.
        (stored("v1", debt_ratio=0.2), OVER, False, "rule"),
        (stored("v1", debt_ratio=0.2), OVER, True, "either"),
        (stored("v1"), stored("v2", f"{BUSINESS}weapons: missiles"), False, "rule"),
        (stored("v1"), stored("v2", f"{BUSINESS}weapons: missiles"), True, "either"),
        # The screen read a newer report than the last one did, whatever day it was filed.
        (
            stored("v1", debt_ratio=0.2, shares_outstanding=1e8),
            stored("v2", DEBT, debt_ratio=0.3, shares_outstanding=1.01e8),
            False,
            "either",
        ),
        (
            stored("v1", debt_ratio=0.2, receivables_ratio=0.10),
            stored("v2", DEBT, debt_ratio=0.3, receivables_ratio=0.12),
            False,
            "either",
        ),
        # Only the price moved, even with a report between them.
        (stored("v1", cap=1.5e10, debt_ratio=0.2), OVER, True, "company"),
        # Nothing moved but the limit.
        (stored("v1", debt_ratio=0.3), OVER, False, "rule"),
        # One method: the company, whatever moved.
        (stored("v2", debt_ratio=0.2), OVER, False, "company"),
        (stored("v2"), stored("v2", FUND), False, None),
        (stored("v2"), stored("v2", f"{BUSINESS}weapons: missiles"), True, None),
        # A figure is missing.
        (stored("v1", debt_ratio=None), OVER, False, "either"),
        (stored("v1", cap=0.0, debt_ratio=0.2), OVER, False, "either"),
        (stored("v2", debt_ratio=None), OVER, False, None),
        # Not a change between halal and not.
        (stored("v1"), stored("v2"), False, None),
        (stored("v1", FUND), OVER, False, None),
        # Held back from the bots: it passes.
        (stored("v1"), stored("v2", FOREIGN_HELD_BACK, verdict="doubtful"), False, None),
        (stored("v1", FOREIGN_HELD_BACK, verdict="doubtful"), stored("v2"), False, None),
    ],
)
def test_each_case(older: Stored, newer: Stored, filed: bool, why: str | None) -> None:
    assert word(older, newer, filed=filed) == why


CASH = "cash and interest-bearing securities / market cap 31.5% >= 30%"


def _both(s: Stored, *also: str) -> Stored:
    return Stored(s.verdict, [*s.reasons, *also], s.method, s.metrics)


def test_every_reason_is_asked_about() -> None:
    """The first reason alone said the opposite of the truth in these."""
    was = _both(stored("v17", DEBT, cap=1e10, debt_ratio=0.30, cash_ratio=0.315), CASH)
    # Its debt cleared by the price, its cash only by our rule: without the rule, still out.
    now = stored("v18", cap=1.01e10, debt_ratio=0.30 / 1.01, cash_ratio=0.12)
    assert word(was, now, filed=False) == "either"
    # Both by the price.
    now = stored("v18", cap=1.1e10, debt_ratio=0.30 / 1.1, cash_ratio=0.315 / 1.1)
    assert word(was, now, filed=False) == "company"
    # Our rule recounts its debt, but its cash went over by the price: out either way.
    was = stored("v16", cap=1e10, debt_ratio=0.25, cash_ratio=0.295)
    cap = 1e10 * 0.295 / 0.315
    now = _both(stored("v17", DEBT, cap=cap, debt_ratio=0.30, cash_ratio=0.315), CASH)
    assert word(was, now, filed=False) == "company"
    # Both by our rule.
    now = _both(stored("v17", DEBT, cap=1e10, debt_ratio=0.30, cash_ratio=0.315), CASH)
    assert word(was, now, filed=False) == "rule"


def test_the_reasons_read_here_are_the_ones_the_screen_writes() -> None:
    """Each ratio over its limit, as the screen itself puts it."""
    base: dict[str, Any] = {
        "symbol": "AAA",
        "sic": 3674,
        "shares_outstanding": 1e8,
        "price": 10.0,
        "interest_bearing_debt": 0.0,
        "cash_and_securities": 0.0,
        "interest_income": 0.0,
        "revenue": 1e9,
        "receivables": 0.0,
    }
    passed = screen(Fundamentals(**base))
    assert passed.verdict == "halal"
    for field in (
        "interest_bearing_debt",
        "cash_and_securities",
        "interest_income",
        "receivables",
    ):
        failed = screen(Fundamentals(**{**base, field: 6e8}))
        assert failed.verdict == "not_halal"
        older = Stored("halal", [], "v1", passed.metrics)
        newer = Stored(failed.verdict, failed.reasons, "v1", failed.metrics)
        # One method, and a reason that is a ratio: only then is it the company.
        assert word(older, newer, filed=False) == "company", field


# ── what the table carries ──────────────────────────────────────────

NEW, OLD, OLDER = date(2026, 12, 26), date(2026, 12, 23), date(2026, 12, 22)
THURSDAY = date(2026, 12, 24)
PASSING = {
    "debt_ratio": 0.1,
    "cash_ratio": 0.05,
    "receivables_ratio": 0.0,
    "impure_income_ratio": 0.01,
    "market_cap": 1e10,
    "shares_outstanding": 1e8,
}
OVER_DEBT = {**PASSING, "debt_ratio": 0.35}


async def _december(engine: AsyncEngine) -> None:
    """Three screens by two methods, and two sessions of closes."""
    over = "interest-bearing debt / market cap 35.0% >= 30%"
    held = {**PASSING, "cash_ratio": 0.27, "accounts": "20-F to 2025-12-31"}
    rows: list[tuple[str, date, str, str, str | None, dict[str, Any]]] = [
        ("AAA", d, m, "halal", None, PASSING) for d, m in ((NEW, "v2"), (OLD, "v2"), (OLDER, "v1"))
    ]
    rows += [
        ("RULE", NEW, "v2", "not_halal", over, OVER_DEBT),
        ("RULE", OLD, "v2", "not_halal", over, OVER_DEBT),
        ("RULE", OLDER, "v1", "halal", None, PASSING),
        ("FILED", OLD, "v2", "not_halal", over, OVER_DEBT),
        ("FILED", OLDER, "v1", "halal", None, PASSING),
        ("BACK", NEW, "v2", "halal", None, PASSING),
        ("BACK", OLD, "v2", "not_halal", over, OVER_DEBT),
        ("ABROAD", NEW, "v2", "doubtful", FOREIGN_HELD_BACK, held),
        ("ABROAD", OLD, "v2", "doubtful", FOREIGN_HELD_BACK, held),
        ("FAILS", NEW, "v2", "doubtful", "accounts (foreign issuer: unread)", {}),
    ]
    async with engine.begin() as conn:
        for symbol, day, method, verdict, reason, metrics in rows:
            await conn.execute(
                text(
                    "INSERT INTO halal_screen_results (as_of, symbol, sic_description, verdict, "
                    "reasons, metrics, method, screened_at) VALUES (:d, :s, 'Semiconductors', :v, "
                    "CAST(:r AS JSONB), CAST(:m AS JSONB), :k, now())"
                ),
                {
                    "d": day,
                    "s": symbol,
                    "v": verdict,
                    "r": json.dumps([reason] if reason else []),
                    "m": json.dumps(metrics),
                    "k": method,
                },
            )
        for symbol in ("AAA", "BACK"):
            for day, close in ((OLD, 100.0), (THURSDAY, 101.0)):
                await conn.execute(
                    text(
                        "INSERT INTO daily_bars (symbol, day, adjustment, open, high, low, close, "
                        "volume, fetched_at) VALUES (:s, :d, 'all', :c, :c, :c, :c, 1, now())"
                    ),
                    {"s": symbol, "d": day, "c": close},
                )
        await conn.execute(
            text(
                "INSERT INTO events (source, source_id, kind, symbol, published_at, seen_at) "
                "VALUES ('t', '1', '10-q', 'FILED', :a, now())"
            ),
            {"a": datetime(2026, 12, 22, 17, 0, tzinfo=MARKET_TZ)},
        )


async def test_find_says_why_and_who_is_held_back(engine: AsyncEngine, tmp_path) -> None:
    await _december(engine)
    shelf = Shelf(tmp_path)
    for symbol in ("ABROAD", "FAILS"):
        shelf.star(symbol, True)
    out = await table.build(engine, shelf, today=NEW)

    stocks = {s["symbol"]: s for s in out["stocks"]}
    assert "because" not in stocks["AAA"]
    assert stocks["BACK"]["because"] == {"2026-12-26": "company"}
    gone = {s["symbol"]: s for s in out["gone"]}
    assert gone["RULE"]["because"] == {"2026-12-23": "rule"}
    assert gone["FILED"]["because"] == {"2026-12-23": "either"}
    assert gone["ABROAD"] == {
        "symbol": "ABROAD",
        "name": "ABROAD",
        "history": ["doubtful", "doubtful", None],
        "held_back": True,
        "grade": "C",
    }
    assert set(gone["FAILS"]) == {"symbol", "name", "history"}

    # The sample is this answer, so it cannot say what the server does not.
    kept = {**out, "late": None, "lenses": []}
    assert json.loads(SAMPLE.read_text()) == json.loads(json.dumps(kept))


async def test_filings_that_cannot_be_read_may_have_come(
    engine: AsyncEngine, tmp_path, monkeypatch
) -> None:
    await _december(engine)
    monkeypatch.setattr(table.because, "FILINGS", (object(),))  # the query fails
    out = await table.build(engine, Shelf(tmp_path), today=NEW)
    gone = {s["symbol"]: s for s in out["gone"]}
    assert gone["RULE"]["because"] == {"2026-12-23": "either"}
