"""Figures the screen must not take for what they are not: another currency, a missing tag, a
changed depositary share, a likeness of names, a damaged price."""

from __future__ import annotations

from collections.abc import Mapping
from datetime import date

import pytest
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncEngine

from halal_trader.compliance import businesses_read
from halal_trader.compliance.aaoifi import ScreenResult
from halal_trader.compliance.etf_holdings import Holding
from halal_trader.compliance.index_veto import (
    HOLDS,
    UNVERIFIED,
    apply_veto,
    held_exactly,
    require_board,
    view_of,
)
from halal_trader.compliance.runner import _sales, run_screen
from halal_trader.compliance.sec import Company, Fact
from halal_trader.compliance.successors import lineage

DAY = date(2026, 12, 18)
SEPTEMBER = date(2026, 9, 30)
YEAR = date(2025, 12, 31)
CLEAN = {
    "EntityCommonStockSharesOutstanding": 1_000.0,
    "LongTermDebt": 5_000.0,
    "CashAndCashEquivalentsAtCarryingValue": 1_000.0,
    "AccountsReceivableNetCurrent": 100.0,
    "Assets": 50_000.0,
    "Revenues": 10_000.0,
}


class OneCompany:
    """SEC, for one company CO: ``facts`` maps a concept (or concept and unit) to its value."""

    def __init__(
        self, facts: Mapping[str, float], *, cik: int = 1, sic: int = 7372, foreign: bool = False
    ) -> None:
        self.facts, self.cik, self.code, self.foreign = facts, cik, sic, foreign

    async def companies(self) -> dict[str, Company]:
        return {"CO": Company(self.cik, "CO", "CO INC")}

    async def sic(self, cik: int) -> tuple[int | None, str]:
        return self.code, "made up"

    async def foreign_filer(self, cik: int) -> bool:
        return self.foreign

    async def annual_reports(self, cik: int) -> list[tuple[str, date]]:
        return []

    def filed(self, accn: str) -> date | None:
        return None

    async def text(self, url: str) -> str | None:
        return None

    async def frame(self, taxonomy: str, concept: str, unit: str, period: str) -> dict[int, Fact]:
        key = concept if unit in ("USD", "shares") else f"{concept} {unit}"
        if (value := self.facts.get(key)) is None:
            return {}
        return {self.cik: Fact(value, SEPTEMBER if period.endswith("I") else YEAR, "a")}


async def bars(engine: AsyncEngine, *rows: tuple[date, float, float]) -> None:
    """CO's (day, raw close, adjusted close)."""
    async with engine.begin() as conn:
        await conn.execute(
            text(
                "INSERT INTO daily_bars (symbol, day, adjustment, open, high, low, close, "
                "volume, fetched_at) VALUES ('CO', :d, :a, :c, :c, :c, :c, 1, now())"
            ),
            [
                {"d": d, "a": a, "c": c}
                for d, raw, adj in rows
                for a, c in (("raw", raw), ("all", adj))
            ],
        )


async def _screened(engine: AsyncEngine, sec: OneCompany) -> ScreenResult:
    (r,) = await run_screen(sec, engine, ["CO"], DAY)  # type: ignore[arg-type]
    return r


@pytest.fixture(autouse=True)
def read(monkeypatch: pytest.MonkeyPatch) -> None:
    for cik in (1, 1651308):
        monkeypatch.setitem(businesses_read.READ, cik, "Co Inc.")


async def test_the_made_up_company_passes_as_it_stands(engine: AsyncEngine) -> None:
    await bars(engine, (DAY, 100.0, 100.0))
    assert (await _screened(engine, OneCompany(CLEAN))).verdict == "halal"


async def test_accounts_in_another_currency_never_pass_on_the_dollars_in_them(
    engine: AsyncEngine,
) -> None:
    """Imperial Oil files a 10-K in Canadian dollars: C$3.4B of debt read as none, and a
    dollar tag for its cash and its revenue was all it wanted to pass."""
    await bars(engine, (DAY, 100.0, 100.0))
    imo = {k: v for k, v in CLEAN.items() if k not in ("LongTermDebt", "Assets")}
    r = await _screened(engine, OneCompany({**imo, "Assets CAD": 42_000.0}))
    assert r.verdict == "doubtful" and any("foreign issuer" in x for x in r.reasons)
    # Chinese companies put a dollar column beside their yuan: that is a translation of a part.
    r = await _screened(engine, OneCompany({**CLEAN, "Assets CNY": 350_000.0}))
    assert r.verdict == "doubtful"


async def test_a_10k_filer_of_depositary_shares_is_known_whatever_its_listed_name(
    engine: AsyncEngine,
) -> None:
    await bars(engine, (DAY, 100.0, 100.0))
    assert (await _screened(engine, OneCompany(CLEAN, cik=1651308))).verdict == "doubtful"


@pytest.mark.parametrize("tag", ["LongTermDebt", "AccountsReceivableNetCurrent"])
async def test_what_a_foreign_company_does_not_tag_is_missing_and_not_nought(
    engine: AsyncEngine, tag: str
) -> None:
    await bars(engine, (DAY, 100.0, 100.0))
    without = {k: v for k, v in CLEAN.items() if k != tag}
    assert (await _screened(engine, OneCompany(without))).verdict == "halal"  # a US one owes none
    r = await _screened(engine, OneCompany(without, foreign=True))
    key = "debt_ratio" if tag == "LongTermDebt" else "receivables_ratio"
    assert r.verdict == "doubtful" and r.metrics[key] is None


async def test_a_new_ratio_of_depositary_shares_is_no_split_of_the_ordinary_ones(
    engine: AsyncEngine,
) -> None:
    """Embraer's US share stood for four ordinary ones until 13 November 2026, then for one.
    Its price fell to a quarter, and 723 million shares were counted as 2.9 billion."""
    await bars(
        engine,
        (date(2026, 11, 13), 80.0, 20.0),
        (date(2026, 11, 16), 20.0, 20.0),
        (DAY, 20.0, 20.0),
    )
    await _screened(engine, OneCompany(CLEAN, foreign=True))
    async with engine.connect() as conn:
        shares = await conn.scalar(
            text("SELECT metrics->>'shares_outstanding' FROM halal_screen_results")
        )
    assert shares is None or float(shares) == 1_000.0


async def test_closes_below_zero_say_nothing_of_a_companys_value(engine: AsyncEngine) -> None:
    """International Paper's adjusted closes are below zero before its spin-off."""
    past = [(date(2025 + (m > 11), (m % 12) + 1, 15), 40.0, -30.0) for m in range(1, 22)]
    await bars(engine, *past, (DAY, 30.0, 30.0))
    r = await _screened(engine, OneCompany(CLEAN))
    assert r.verdict == "doubtful" and "closes below zero" in r.reasons[0]
    # Its size is still that of a real company: without one, or with one below zero, the
    # range HLAL is taken to judge moves, and a company at its edge with it.
    assert r.metrics["market_cap"] == pytest.approx(30_000.0)
    owes = await _screened(engine, OneCompany({**CLEAN, "LongTermDebt": 20_000.0}))
    assert owes.verdict == "not_halal"


def test_a_nought_beside_a_real_revenue_is_passed_over() -> None:
    nought, real = Fact(0.0, YEAR, "a"), Fact(4_700.0, YEAR, "a")
    older = Fact(4_500.0, date(2024, 12, 31), "b")
    assert _sales([nought, real]) == real  # Flowserve
    assert _sales([nought, None]) == nought  # it sells nothing yet
    assert _sales([nought, older]) == nought  # and an older year's sales are not this year's
    assert _sales([real, nought]) == real and _sales([None]) is None


# ── names ─────────────────────────────────────────────────────────────


def _list(*names: str):  # type: ignore[no-untyped-def]
    return view_of("SPWO", DAY, DAY, [Holding(None, n, "N/A", 1.0) for n in names], {})


def test_a_foreign_company_is_held_only_under_its_whole_name() -> None:
    world = _list("Compass Group PLC")
    for title, holds in (("Compass, Inc.", False), ("COMPASS GROUP PLC", True)):
        passed = ScreenResult("COMP", "halal", [], {"market_cap": 1e9})
        for views, abroad in (([world], []), ([], [world])):  # a US fund's list, or a world fund's
            (r,) = apply_veto([passed], {"COMP": title}, views, abroad=abroad, foreign={"COMP"})
            assert (HOLDS in r.funds.values()) is holds
        (r,) = require_board([passed], {}, {"COMP": title}, [world], foreign={"COMP"}, as_of=DAY)
        assert (r.verdict == "halal") is holds


@pytest.mark.parametrize(
    ("title", "listed"),
    [
        ("ALCON INC", "Alcon AG"),
        ("CANADIAN NATURAL RESOURCES LTD", "CANADIAN NAT RES LTD"),
        ("NOVO NORDISK A S", "Novo Nordisk A/S"),
        ("Sanofi", "Sanofi SA"),
    ],
)
def test_a_company_listed_under_another_name_is_named(title: str, listed: str) -> None:
    assert held_exactly(_list(listed), "X", title)
    assert not held_exactly(_list("Something Else SA"), "X", title)


# ── who has been read, and who is somebody else's successor ───────────


def test_a_company_somebody_has_read_is_not_doubted_for_its_code() -> None:
    coffee = [ScreenResult("BROS", "halal")]
    asked = ({"BROS": 5810}, {}, [])
    (r,) = require_board(coffee, *asked, ciks={"BROS": 1}, as_of=DAY)  # read, by the fixture
    assert (r.verdict, r.activity) == ("halal", None)
    (r,) = require_board(coffee, *asked, ciks={"BROS": 914156}, as_of=DAY)  # nobody has read it
    assert r.verdict == "doubtful" and r.reasons[0].startswith(UNVERIFIED)
    # A screen of a day before the reading is not made to say otherwise.
    (r,) = require_board(coffee, *asked, ciks={"BROS": 1}, as_of=date(2026, 12, 1))
    assert r.verdict == "doubtful"


def test_dutch_bros_waits_for_somebody_to_read_what_food_it_sells() -> None:
    """Its report says it sells food and will sell more; the first reading missed it."""
    coffee = [ScreenResult("BROS", "halal")]
    (r,) = require_board(coffee, {"BROS": 5810}, {}, [], ciks={"BROS": 1866581}, as_of=DAY)
    assert r.verdict == "doubtful" and r.activity == "restaurants (alcohol, pork)"


async def test_a_new_registrant_is_as_foreign_as_the_old_one(engine: AsyncEngine) -> None:
    assert lineage(2134688) == (2134688, 96021)  # Sysco
    assert lineage(2161815) == (2161815, 1001085)  # Brookfield

    class Moved(OneCompany):
        async def foreign_filer(self, cik: int) -> bool:
            return cik == 1001085  # the old one filed 40-Fs; the new one has filed none yet

    await bars(engine, (DAY, 100.0, 100.0))
    r = await _screened(engine, Moved(CLEAN, cik=2161815))
    assert r.verdict == "doubtful" and any("foreign issuer" in x for x in r.reasons)
