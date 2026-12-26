"""Foreign companies: judged on what somebody read in their reports, and bought by no bot.

The companies here are made up, except where a test is about the table itself.
"""

from __future__ import annotations

import json
import re
from collections.abc import Awaitable, Callable
from dataclasses import fields, replace
from datetime import date, timedelta
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncEngine

from halal_trader.compliance import businesses_read, foreign
from halal_trader.compliance.aaoifi import UNOPENED, Fundamentals, ScreenResult, grade, screen
from halal_trader.compliance.boards import Boards
from halal_trader.compliance.etf_holdings import Holding
from halal_trader.compliance.foreign import (
    ACCOUNTS,
    FIGURES,
    FOREIGN_HELD_BACK,
    Accounts,
    accounts_at,
    held_back,
    problems,
)
from halal_trader.compliance.index_veto import IndexView, view_of
from halal_trader.compliance.plain import Plain, read
from halal_trader.compliance.runner import run_screen
from halal_trader.compliance.sec import SecUnavailable
from halal_trader.find import names
from halal_trader.halal import strict
from halal_trader.market_hours import today_eastern
from halal_trader.portfolio import stock_page
from tests.test_screen_guards import CLEAN, OneCompany, bars

DAY = date(2026, 12, 18)
FILED = date(2026, 4, 16)

# At $100 for one US share: worth $100bn, with debt of 10%, leases of 1%, cash of 20%,
# receivables of 2%, and interest of 1.5% of its sales.
ROW = Accounts(
    symbol="CO",
    end=date(2025, 12, 31),
    form="20-F",
    filed=FILED,
    read=date(2026, 12, 17),
    link="https://www.sec.gov/Archives/edgar/data/1/000000000126000001/co.htm",
    currency="TWD",
    per_dollar=32.0,
    debt=320_000,
    leases=32_000,
    cash=640_000,
    receivables=64_000,
    revenue=3_200_000,
    interest=48_000,
    shares=5_000,
    per_us_share=5,
)
WORLD = Boards(abroad=(view_of("SPWO", DAY, DAY, [Holding("CO", "Co Inc", "N/A", 1.0)], {}),))
SILENT = Boards(
    funds=(IndexView("HLAL", DAY, frozenset(), frozenset(), DAY),),
    abroad=(IndexView("SPWO", DAY, frozenset(), frozenset(), DAY),),
)


class Abroad(OneCompany):
    """A foreign company whose SEC tags, read as a US company's, would pass."""

    def __init__(self, *reports: tuple[str, date], sic: int = 3674, cik: int = 1) -> None:
        super().__init__(CLEAN, cik=cik, sic=sic, foreign=True)
        self.reports = list(reports) or [("20-F", FILED), ("20-F", date(2025, 4, 17))]

    async def annual_reports(self, cik: int) -> list[tuple[str, date]]:
        return self.reports


@pytest.fixture
def row(monkeypatch: pytest.MonkeyPatch) -> Callable[..., None]:
    def put(cik: int = 1, **changed: Any) -> None:
        monkeypatch.setitem(ACCOUNTS, cik, replace(ROW, **changed))

    return put


async def _screened(
    engine: AsyncEngine,
    sec: OneCompany | None = None,
    *,
    boards: Boards = WORLD,
    as_of: date = DAY,
    prices: bool = True,
) -> tuple[ScreenResult, dict[str, Any]]:
    """The result, and the metrics as they are stored."""
    if prices:
        await bars(engine, (DAY - timedelta(days=9), 100.0, 100.0), (DAY, 100.0, 100.0))
    (r,) = await run_screen(sec or Abroad(), engine, ["CO"], as_of, boards=boards)  # type: ignore[arg-type]
    async with engine.connect() as conn:
        stored = await conn.scalar(text("SELECT metrics FROM halal_screen_results"))
    return r, dict(stored)


# ── the judging, end to end ───────────────────────────────────────────


async def test_a_company_whose_report_was_read_passes_and_is_held_back(
    engine: AsyncEngine, row: Callable[..., None]
) -> None:
    row()
    r, stored = await _screened(engine)
    assert (r.verdict, r.reasons) == ("doubtful", [FOREIGN_HELD_BACK])
    assert held_back(r.verdict, r.reasons)
    ratios = [stored[k] for k in ("debt_ratio", "debt_ratio_without_leases", "cash_ratio")]
    assert ratios == pytest.approx([0.11, 0.10, 0.20])
    assert stored["receivables_ratio"] == pytest.approx(0.02)
    assert stored["impure_income_ratio"] == pytest.approx(0.015)
    assert stored["held_back"] == "C+"  # cash uses two thirds of its limit
    assert stored["accounts"] == "20-F to 2025-12-31, in TWD"
    # The count is of US shares, for whoever multiplies it by the price; the filed one beside.
    assert stored["shares_outstanding"] == 1e9 and stored["shares_as_filed"] == 5e9
    assert stored["market_cap"] == pytest.approx(100e9)


async def test_the_switch_is_all_that_holds_it_back(
    engine: AsyncEngine, row: Callable[..., None], monkeypatch: pytest.MonkeyPatch
) -> None:
    assert foreign.FOREIGN_TRADED is False  # the operator's, after 30 January 2027
    monkeypatch.setattr(foreign, "FOREIGN_TRADED", True)
    row()
    r, stored = await _screened(engine)
    assert (r.verdict, r.reasons, r.held_back) == ("halal", [], None)
    assert "held_back" not in stored


async def test_without_a_row_nothing_sec_serves_gives_a_verdict(engine: AsyncEngine) -> None:
    r, stored = await _screened(engine)
    assert (r.verdict, r.reasons) == ("doubtful", [f"not computable: {UNOPENED}"])
    for key in ("market_cap", "debt_ratio", "cash_ratio", "impure_income_ratio", "revenue"):
        assert stored[key] is None  # CLEAN has every one of them


@pytest.mark.parametrize("figure", sorted(FIGURES))
async def test_any_blank_is_doubtful_and_never_a_nought(
    engine: AsyncEngine, row: Callable[..., None], figure: str
) -> None:
    row(**{figure: None})
    r, _ = await _screened(engine)
    assert r.verdict == "doubtful" and not held_back(r.verdict, r.reasons)
    assert FIGURES[figure] in r.reasons[0]
    # Nor is it a failure, when another figure is over its limit.
    other = {"debt": 9e6} if figure != "debt" else {"cash": 9e6}
    row(**{figure: None, **other})
    r, _ = await _screened(engine, prices=False)
    assert r.verdict == "doubtful"


@pytest.mark.parametrize("ratio", [5, 1, 0.5, 0.1])
async def test_the_ratio_of_us_shares_sets_the_companys_value(
    engine: AsyncEngine, row: Callable[..., None], ratio: float
) -> None:
    """Taiwan Semiconductor at one for one would be worth five times too much, and weigh
    five times too much in the core; Genmab's US share is a tenth of an ordinary one."""
    row(per_us_share=ratio)
    r, stored = await _screened(engine)
    assert stored["shares_outstanding"] == pytest.approx(5e9 / ratio)
    assert stored["price"] * stored["shares_outstanding"] == pytest.approx(500e9 / ratio)
    assert r.metrics["market_cap"] == pytest.approx(500e9 / ratio)


async def test_a_fraction_of_a_share_clears_what_whole_ones_would_fail(
    engine: AsyncEngine, row: Callable[..., None]
) -> None:
    row(shares=500, per_us_share=1)  # $50bn: 22% of debt with leases, 40% of cash
    r, _ = await _screened(engine)
    assert r.verdict == "not_halal"
    row(shares=500, per_us_share=0.5)
    r, _ = await _screened(engine, prices=False)
    assert held_back(r.verdict, r.reasons)


async def test_a_depositary_change_after_the_report_moves_the_us_shares_only(
    engine: AsyncEngine, row: Callable[..., None]
) -> None:
    """Embraer: four ordinary shares to one US share in the report of March 2026, one to one
    since 16 November, when the price fell to a quarter. The company is worth the same."""
    row(per_us_share=4, shares=4_000)
    await bars(
        engine,
        (date(2026, 11, 13), 400.0, 100.0),
        (date(2026, 11, 16), 100.0, 100.0),
        (DAY, 100.0, 100.0),
    )
    _, stored = await _screened(engine, prices=False)
    assert stored["shares_as_filed"] == 4e9 and stored["ordinary_per_us_share"] == 4
    assert stored["shares_outstanding"] == pytest.approx(4e9)  # 1,000m, each now four
    # A report that came after the change says one to one itself, and nothing is applied.
    row(per_us_share=1, shares=4_000, end=date(2026, 6, 30), filed=date(2026, 11, 20))
    _, stored = await _screened(engine, Abroad(("20-F", date(2026, 11, 20))), prices=False)
    assert stored["shares_outstanding"] == pytest.approx(4e9)


def _months(change: date, before: float, after: float) -> list[tuple[date, float, float]]:
    """A close at each month's end, and around ``change``; the bars are never adjusted for it."""
    ends = [date(y, m, 28) for y in (2024, 2025, 2026) for m in range(1, 13)]
    days = {*(d for d in ends if d <= DAY), change - timedelta(days=3), change, DAY}
    return [(d, p, p) for d in sorted(days) for p in [before if d < change else after]]


@pytest.mark.parametrize(
    ("change", "before", "after"),
    [
        # One US share goes from 5 ordinary ones to 10 after the report: 30% of debt read as 25%.
        (date(2026, 6, 15), 100.0, 200.0),
        # From 10 to 5 before a report that says 5, on a day it also rose 1%: 32% read as 21%.
        (date(2025, 9, 15), 200.0, 101.0),
    ],
)
async def test_a_jump_nobody_has_looked_at_may_be_a_new_ratio(
    engine: AsyncEngine, row: Callable[..., None], change: date, before: float, after: float
) -> None:
    """AstraZeneca's US share went from half an ordinary one to a whole one on 2 February 2026.
    Its price went from 92.77 to 188.41, and our bars were never adjusted."""
    row(debt=650_000)
    await bars(engine, *_months(change, before, after))
    r, stored = await _screened(engine, prices=False)
    assert r.verdict == "doubtful" and not held_back(r.verdict, r.reasons)
    assert stored["market_cap"] is None
    assert _said(r).why.startswith(
        f"A foreign company. Its price jumped on {change.day} {change:%B %Y}, and we have not "
    )
    # Once somebody has found that the price itself moved, it is a price like another.
    row(debt=650_000, jumps_seen=(change,))
    r, stored = await _screened(engine, prices=False)
    assert held_back(r.verdict, r.reasons) and stored["market_cap"] is not None
    row(debt=650_000, jumps_seen=(change - timedelta(days=1),))
    r, _ = await _screened(engine, prices=False)
    assert not held_back(r.verdict, r.reasons)


async def test_a_small_consolidation_after_the_report_makes_the_shares_fewer(
    engine: AsyncEngine, row: Callable[..., None]
) -> None:
    """Unilever made 8 shares of 9 in December 2025, Thomson Reuters 0.98456 of one in May
    2026. The prices before are adjusted up, and the report counts the old shares."""
    row(debt=928_000)  # 30.0% with its leases
    await bars(
        engine,
        (date(2026, 6, 12), 100.0, 112.5),
        (date(2026, 6, 15), 112.5, 112.5),
        (DAY, 112.5, 112.5),
    )
    r, stored = await _screened(engine, prices=False)
    assert stored["shares_outstanding"] == pytest.approx(1e9 * 8 / 9)
    assert stored["debt_ratio"] == pytest.approx(0.30) and not held_back(r.verdict, r.reasons)
    # A report that came after it counts the new ones.
    row(debt=928_000, end=date(2026, 5, 31), filed=date(2026, 6, 20))
    _, stored = await _screened(engine, Abroad(("20-F", date(2026, 6, 20))), prices=False)
    assert stored["shares_outstanding"] == pytest.approx(1e9)


async def test_a_dividend_makes_no_share_fewer(
    engine: AsyncEngine, row: Callable[..., None]
) -> None:
    row()
    await bars(engine, (date(2026, 6, 12), 100.0, 90.0), (DAY, 90.0, 90.0))
    _, stored = await _screened(engine, prices=False)
    assert stored["shares_outstanding"] == pytest.approx(1e9)


async def test_one_record_sec_does_not_serve_is_not_the_whole_screen(
    engine: AsyncEngine, row: Callable[..., None]
) -> None:
    """``_records`` lets a few go. A company known as foreign by its listed name was asked
    for again, and that stopped the run."""

    class Down(Abroad):
        async def sic(self, cik: int) -> tuple[int | None, str]:
            raise SecUnavailable("submissions: HTTP 503 after 5 tries")

        async def annual_reports(self, cik: int) -> list[tuple[str, date]]:
            await self.sic(cik)
            return []

    row()
    async with engine.begin() as conn:
        await conn.execute(
            text(
                "INSERT INTO market_assets (symbol, name, exchange, status, tradable, "
                "fractionable, synced_at) VALUES ('CO', 'Co Inc American Depositary Shares', "
                "'NYSE', 'active', true, true, now())"
            )
        )
    r, stored = await _screened(engine, Down())
    assert r.verdict == "doubtful" and stored["market_cap"] is None
    assert _said(r).why == (
        "A foreign company. We have read its accounts, but could not check them when we last "
        "screened it. A halal world fund holds it."
    )


@pytest.mark.parametrize(
    ("filed", "as_of", "why"),
    [
        ([("20-F", FILED), ("20-F", date(2026, 12, 10))], DAY, "newer ones on 2026-12-10"),
        ([("20-F", FILED), ("10-K", date(2026, 12, 10))], DAY, "newer ones"),  # changed its form
        ([("20-F", FILED), ("20-F/A", date(2026, 12, 18))], DAY, "newer ones"),  # after the reading
        ([("40-F", FILED)], DAY, "not in the record"),
        ([("20-F", date(2025, 4, 17))], DAY, "not in the record"),
    ],
)
async def test_a_row_ends_with_the_report_it_was_read_from(
    engine: AsyncEngine,
    row: Callable[..., None],
    filed: list[tuple[str, date]],
    as_of: date,
    why: str,
) -> None:
    row()
    r, stored = await _screened(engine, Abroad(*filed), as_of=as_of)
    assert r.verdict == "doubtful" and why in r.reasons[0] and stored["market_cap"] is None


def test_a_row_lasts_fifteen_months_and_begins_with_its_filing(row: Callable[..., None]) -> None:
    row()
    reports = [("20-F", FILED), ("20-F/A", date(2026, 6, 1))]  # amended before it was read
    assert accounts_at(1, "CO", date(2027, 4, 1), reports) == (ROW, None)
    late, why = accounts_at(1, "CO", date(2027, 4, 2), reports)
    assert late is None and "over 15 months old" in (why or "")
    # A screen of a past day does not know a report of later, in the table or at SEC.
    assert accounts_at(1, "CO", date(2026, 4, 15), reports) == (None, UNOPENED)
    later = [*reports, ("20-F", date(2027, 4, 15))]
    assert accounts_at(1, "CO", date(2027, 4, 1), later) == (ROW, None)
    # And the ratio is of one US line: another line of the company has none here.
    assert accounts_at(1, "CO.B", DAY, reports) == (None, UNOPENED)
    assert accounts_at(2, "CO", DAY, reports) == (None, UNOPENED)


async def test_a_10k_filer_of_depositary_shares_needs_a_row_too(
    engine: AsyncEngine, row: Callable[..., None]
) -> None:
    """BeOne files 10-Ks, and its listed name here does not say what it is."""

    class BeOne(Abroad):
        async def foreign_filer(self, cik: int) -> bool:
            return False

    beone = BeOne(("10-K", FILED), cik=1651308)
    r, _ = await _screened(engine, beone)
    assert r.reasons == [f"not computable: {UNOPENED}"]
    link = ROW.link.replace("/1/", "/1651308/")
    row(1651308, form="10-K", link=link, per_us_share=13)
    r, stored = await _screened(engine, beone, prices=False)
    assert stored["shares_outstanding"] == pytest.approx(5e9 / 13)


# ── leases, margins, interest ─────────────────────────────────────────


def _f(**kw: Any) -> Fundamentals:
    base = Fundamentals(
        symbol="CO",
        sic=3674,
        shares_outstanding=1_000.0,
        price=100.0,  # worth 100,000
        interest_bearing_debt=10_000.0,
        leases=1_000.0,
        cash_and_securities=20_000.0,
        interest_income=1_500.0,
        revenue=100_000.0,
        receivables=2_000.0,
        foreign_filer=True,
        accounts="20-F to 2025-12-31, in USD",
    )
    return replace(base, **kw)


def _said(r: ScreenResult) -> Plain:
    return read(r.verdict, r.reasons, {**r.metrics, **r.said()})


@pytest.mark.parametrize(
    ("debt", "leases", "verdict", "words"),
    [
        (10_000.0, 1_000.0, "halal", "Its own numbers pass."),
        (
            20_000.0,
            15_000.0,
            "doubtful",
            "A foreign company. Whether its debt passes depends on how its leases are counted: "
            "20.0% without them, 35.0% with them. The limit is 30%.",
        ),
        (28_000.0, 5_000.0, "doubtful", "depends on how its leases are counted"),
        (
            20_000.0,
            8_000.0,
            "doubtful",
            "Debt: 28.0% of its market value, with its leases. The limit is 30%, and we pass a "
            "foreign company only under 27.0%: its accounts reach us once a year.",
        ),
        (
            31_000.0,
            4_000.0,
            "not_halal",
            "Debt: 35.0% of its market value, with its leases. The limit is 30%.",
        ),
    ],
)
def test_a_pass_and_a_failure_each_need_both_ways_of_counting_leases(
    debt: float, leases: float, verdict: str, words: str
) -> None:
    r = screen(_f(interest_bearing_debt=debt, leases=leases, debt_with="its leases"))
    assert r.verdict == verdict and words in _said(r).why


@pytest.mark.parametrize(
    ("kw", "verdict"),
    [
        ({"cash_and_securities": 26_900.0}, "halal"),
        ({"cash_and_securities": 27_100.0}, "doubtful"),
        ({"cash_and_securities": 30_000.0}, "not_halal"),
        ({"interest_income": 4_400.0}, "halal"),
        ({"interest_income": 4_600.0}, "doubtful"),
        ({"interest_income": 5_100.0}, "not_halal"),
        ({"receivables": 44_000.0}, "halal"),
        ({"receivables": 44_200.0}, "doubtful"),
    ],
)
def test_near_a_limit_a_foreign_company_does_not_pass(kw: dict[str, Any], verdict: str) -> None:
    r = screen(_f(**kw))
    assert r.verdict == verdict
    # A company whose accounts come every quarter is held to the limit itself.
    if verdict != "not_halal":
        at_home = replace(_f(**kw), foreign_filer=False, accounts=None)
        assert screen(at_home).verdict == "halal"


def test_a_line_that_mixes_bonds_with_shares_says_so() -> None:
    mixed = "shares of other companies on the same line"
    assert _said(screen(_f(cash_and_securities=41_000.0, cash_with=mixed))).why == (
        f"Cash and bonds: 41.0% of its market value, with {mixed}. The limit is 30%."
    )


@pytest.mark.parametrize(("named", "expected"), [(48_000, 0.015), (1_000, 0.010), (0, 0.010)])
async def test_the_estimate_on_its_cash_is_the_least_its_interest_can_be(
    engine: AsyncEngine, row: Callable[..., None], named: float, expected: float
) -> None:
    row(interest=named)
    _, stored = await _screened(engine)
    assert stored["impure_income_ratio"] == pytest.approx(expected)


def test_a_foreign_company_never_passes_without_its_report() -> None:
    """Whatever figures it is given: SEC's tags of it have hidden debt before."""
    for kw in ({}, {"interest_bearing_debt": 90_000.0}, {"interest_bearing_debt": 0.0}):
        r = screen(_f(accounts=None, **kw))
        assert (r.verdict, r.reasons) == ("doubtful", [f"not computable: {UNOPENED}"])
    # A business we do not accept needs no accounts.
    assert screen(_f(accounts=None, sic=6021)).verdict == "not_halal"


# ── whose word lets it pass ───────────────────────────────────────────


async def test_good_numbers_alone_are_not_enough(
    engine: AsyncEngine, row: Callable[..., None], monkeypatch: pytest.MonkeyPatch
) -> None:
    row()
    r, _ = await _screened(engine, boards=SILENT)  # SPWO's silence says nothing either way
    assert r.verdict == "doubtful" and "nobody has read what it does" in r.reasons[0]
    assert "SPWO" not in r.funds and FOREIGN_HELD_BACK not in r.reasons
    monkeypatch.setitem(businesses_read.READ, 1, "Co Inc.")
    r, stored = await _screened(engine, boards=SILENT, prices=False)
    assert held_back(r.verdict, r.reasons)
    assert "rests on our own count" in read(r.verdict, r.reasons, stored).why


async def test_a_maker_of_aircraft_no_fund_holds_stays_shut(
    engine: AsyncEngine, row: Callable[..., None]
) -> None:
    """Embraer also sells to air forces."""
    embraer = Abroad(sic=3721, cik=1355444)
    row(1355444, link=ROW.link.replace("/1/", "/1355444/"))
    r, stored = await _screened(engine, embraer, boards=SILENT)
    assert r.verdict == "doubtful" and not held_back(r.verdict, r.reasons)
    assert read(r.verdict, r.reasons, stored) == Plain(
        "unknown", "Part of its work may be for weapons, and no halal fund holds it."
    )


# ── what a person is told ─────────────────────────────────────────────


def _row(result: ScreenResult, **metrics: Any) -> Any:
    return SimpleNamespace(
        symbol="CO",
        as_of=DAY,
        verdict=result.verdict,
        reasons=result.reasons,
        metrics={**result.metrics, **result.said(), **metrics},
        sic_description="Semiconductors",
        name="Co Inc. American Depositary Shares",
    )


async def test_a_person_is_told_it_passes_and_that_the_bots_do_not_buy_it(
    engine: AsyncEngine, row: Callable[..., None]
) -> None:
    row()
    r, stored = await _screened(engine)
    kept = _row(r, **stored)
    said = names.entry(kept)
    assert (said["state"], said["grade"], said["market_cap"]) == ("passes", "C+", 1e11)
    assert said["why"] == (
        "Its own numbers pass, and a halal world fund holds it. Our bots do not buy it yet."
    )
    page = stock_page.halal_view(kept)
    assert (page["state"], page["why"], page["grade"]) == ("passes", said["why"], "C+")
    assert page["verdict"] == "doubtful"  # what the bots read


@pytest.mark.parametrize(
    ("changed", "reports", "words"),
    [
        (None, [], "A foreign company. We do not read its accounts yet."),
        ({}, [("20-F", date(2026, 12, 1))], "It has filed newer accounts than the ones we read."),
        ({"end": date(2025, 6, 30)}, [], "are to 30 June 2025, too old to go by."),
        ({"debt": None}, [], "Its report does not give every number we need."),
        ({"per_dollar": 0.03}, [], "but could not check them when we last screened it."),
        (
            {"filed": date(2026, 4, 17)},
            [("20-F", FILED)],
            "but could not check them when we last screened it.",
        ),
    ],
)
async def test_each_reason_a_report_cannot_be_used_has_its_words(
    engine: AsyncEngine,
    row: Callable[..., None],
    changed: dict[str, Any] | None,
    reports: list[tuple[str, date]],
    words: str,
) -> None:
    if changed is not None:
        old = {"filed": date(2025, 10, 1)} if "end" in changed else {}
        row(**{**changed, **old})
        if "filed" not in changed:
            reports = [("20-F", old.get("filed", FILED)), *reports]
    r, stored = await _screened(engine, Abroad(*reports), boards=SILENT)
    said = names.entry(_row(r, **stored))
    assert said["state"] == "unknown" and said["why"].endswith(words)
    assert said["market_cap"] is None and said["grade"] is None


# ── no bot can buy it, and no list of halal stocks has it ─────────────


async def _today(engine: AsyncEngine) -> date:
    """Today's screen: HOME passes; CO is held back, is larger, and has the better grade."""
    today = today_eastern()
    best = {
        "debt_ratio": 0.0,
        "cash_ratio": 0.0,
        "receivables_ratio": 0.0,
        "impure_income_ratio": 0.0,
        "price": 100.0,
    }
    home = {**best, "shares_outstanding": 1e9, "market_cap": 1e11, "cash_ratio": 0.2}
    away = {
        **best,
        "shares_outstanding": 1e10,
        "market_cap": 1e12,
        "funds": {"SPWO": "holds"},
        "accounts": "20-F to 2025-12-31, in USD",
        "held_back": "A+",
    }
    async with engine.begin() as conn:
        for symbol, cik, verdict, reasons, metrics in (
            ("HOME", 11, "halal", [], home),
            ("CO", 12, "doubtful", [FOREIGN_HELD_BACK], away),
        ):
            await conn.execute(
                text(
                    "INSERT INTO halal_screen_results (as_of, symbol, cik, sic_description, "
                    "verdict, reasons, metrics, method, screened_at) VALUES (:a, :s, :c, "
                    "'Semiconductors & Related Devices', :v, CAST(:r AS JSONB), "
                    "CAST(:m AS JSONB), 'aaoifi-sec-v18', now())"
                ),
                {
                    "a": today,
                    "s": symbol,
                    "c": cik,
                    "v": verdict,
                    "r": json.dumps(reasons),
                    "m": json.dumps(metrics),
                },
            )
            await conn.execute(
                text(
                    "INSERT INTO daily_bars (symbol, day, adjustment, open, high, low, close, "
                    "volume, fetched_at) VALUES (:s, :d, 'all', 100, 100, 100, 100, 1e7, now())"
                ),
                {"s": symbol, "d": today},
            )
            await conn.execute(
                text(
                    "INSERT INTO stock_numbers (symbol, cik, raw, computed_at) "
                    "VALUES (:s, :c, '{}', now())"
                ),
                {"s": symbol, "c": cik},
            )
    return today


async def _gate(engine: AsyncEngine, today: date) -> set[str]:
    asked = {s: await strict.verdict(engine, s, today=today) for s in ("HOME", "CO")}
    return {s for s, v in asked.items() if v.halal}


async def _day_trader(engine: AsyncEngine, today: date) -> set[str]:
    from halal_trader.db.repository import Repository
    from halal_trader.halal.cache import HalalScreener

    screener = HalalScreener(Repository(engine), engine=engine)
    await screener.ensure_cache(force=True)
    at_order = {s for s in ("HOME", "CO") if await screener.is_halal(s)}
    return at_order | set(await screener.get_halal_symbols())


async def _core(engine: AsyncEngine, today: date) -> set[str]:
    from halal_trader.portfolio.core_executor import _screen, is_halal_now

    _, weighed, halal, outside = await _screen(engine, today)
    at_order = {s for s in ("HOME", "CO") if (await is_halal_now(engine, s, today))[0]}
    return at_order | set(weighed) | halal | outside


async def _books(engine: AsyncEngine, today: date) -> set[str]:
    from halal_trader.research.forward_book import _halal_as_of, _screen_caps

    caps = await _screen_caps(engine, today)
    return set(caps[1] if caps else ()) | (await _halal_as_of(engine, today) or set())  # core, s1


async def _agents_desk(engine: AsyncEngine, today: date) -> set[str]:
    from halal_trader.agent.reins import Refused
    from tests.agent._support import FakeAlpaca, desk, order

    bought = set()
    d = desk(engine, FakeAlpaca(HOME=100.0, CO=100.0))
    for symbol in ("HOME", "CO"):
        try:
            await d.buy(order(symbol), session_id=None)
            bought.add(symbol)
        except Refused as why:
            if "not halal" not in str(why):  # HOME may lack something else: it passed this gate
                bought.add(symbol)
    return bought


async def _picks(engine: AsyncEngine, today: date) -> set[str]:
    from halal_trader.recommendation.engine import DailyRecommendationEngine

    chooser: Any = SimpleNamespace(_universe=None, _engine=engine)
    return set(await DailyRecommendationEngine._resolve_universe(chooser))


async def _lab(engine: AsyncEngine, today: date) -> set[str]:
    from halal_trader.lab.writer import _universe

    return set((await _universe(engine))[today])


async def _research(engine: AsyncEngine, today: date) -> set[str]:
    from halal_trader.research.pit import _screens

    return set((await _screens(engine))[today].halal)


async def _lenses(engine: AsyncEngine, today: date) -> set[str]:
    from halal_trader.find import table

    raw = await table.read(engine, on_or_before=today)
    listed = {r["symbol"] for r in table.rows_at(raw, today, screen=today)}
    return listed | {r.symbol for r in raw.rows} | set(raw.history)


async def _peers(engine: AsyncEngine, today: date) -> set[str]:
    from halal_trader.compliance.sectors import company_sector
    from halal_trader.portfolio import stock_numbers

    sector = company_sector("X", "Semiconductors & Related Devices")
    of = await stock_numbers.peers(engine, today, sector, "X")
    return {"HOME"} if len(of) == 1 else {"HOME", "CO"}


@pytest.mark.parametrize(
    "path",
    [
        _gate,
        _day_trader,
        _core,
        _books,
        _agents_desk,
        _picks,
        _lab,
        _research,
        _lenses,
        _peers,
    ],
)
async def test_nothing_a_bot_reads_has_a_held_back_company(
    engine: AsyncEngine, path: Callable[[AsyncEngine, date], Awaitable[set[str]]]
) -> None:
    today = await _today(engine)
    assert await path(engine, today) == {"HOME"}


def test_the_lists_of_halal_stocks_give_it_no_grade() -> None:
    metrics = dict.fromkeys(
        ("debt_ratio", "cash_ratio", "receivables_ratio", "impure_income_ratio"), 0.0
    )
    assert grade("doubtful", metrics) is None
    shown = foreign.grade_shown("doubtful", [FOREIGN_HELD_BACK], metrics)
    assert shown is not None and shown.letter == "A+"
    assert foreign.grade_shown("doubtful", ["not computable: revenue"], metrics) is None
    assert foreign.grade_shown("doubtful", [FOREIGN_HELD_BACK, "another"], metrics) is None


SRC = Path(__file__).parents[1] / "src"


def test_only_what_speaks_to_a_person_can_tell_a_held_back_pass_from_a_doubt() -> None:
    """A bot that read this instead of the verdict would buy it. Whoever adds a file here
    must be putting words before a person."""
    speaks = {
        "compliance/aaoifi.py",  # the field
        "compliance/foreign.py",
        "compliance/plain.py",
        "compliance/preview.py",
        "find/because.py",
        "find/names.py",
        "find/table.py",  # among ``gone`` only: its halal stocks go by the verdict
        "portfolio/stock_page.py",
    }
    knows = re.compile(r"held_back|HELD_BACK|grade_shown|compliance\.plain import")
    found = {
        str(p.relative_to(SRC / "halal_trader"))
        for p in (SRC / "halal_trader").rglob("*.py")
        if knows.search(p.read_text())
    }
    assert found - {"cli/compliance.py"} == speaks  # the command prints the preview
    assert not [p for p in (SRC / "halabot").rglob("*.py") if knows.search(p.read_text())]


# ── the table ─────────────────────────────────────────────────────────


@pytest.mark.parametrize(
    ("wrong", "word"),
    [
        ({"form": "6-K"}, "form"),
        ({"link": "https://www.sec.gov/Archives/edgar/data/2/x.htm"}, "link"),
        ({"link": "https://example.com/data/1/x.htm"}, "link"),
        ({"filed": date(2025, 12, 1)}, "order"),
        ({"read": date(2026, 4, 1)}, "order"),
        ({"end": date(2025, 6, 30)}, "nine months"),
        ({"currency": "XXX"}, "currency"),
        ({"per_dollar": 1 / 32}, "upside down"),
        ({"currency": "EUR", "per_dollar": 1.17}, "upside down"),  # as H.10 prints it
        ({"currency": "USD"}, "to the dollar"),
        ({"currency": "EUR", "per_dollar": 0.85}, "no second rate"),
        ({"currency": "EUR", "per_dollar": 0.85, "per_dollar_ecb": 0.86}, "over 1% apart"),
        ({"debt": -1}, "below zero: debt"),
        ({"revenue": 0}, "nought: revenue"),
        ({"cash": 640_000_000}, "too large"),  # in thousands
        ({"shares": 25_932_500}, "too many"),
        ({"per_us_share": 0}, "nought"),
    ],
)
def test_a_row_that_cannot_be_right_is_refused(
    wrong: dict[str, Any], word: str, row: Callable[..., None]
) -> None:
    assert problems(1, ROW) == []
    assert word in "; ".join(problems(1, replace(ROW, **wrong)))
    row(**wrong)
    kept = replace(ROW, **wrong)
    assert accounts_at(1, "CO", DAY, [(kept.form, kept.filed)])[0] is None


def _pages() -> dict[date, str]:
    folder = Path(__file__).parents[1] / "docs/halal_reads"
    return {date.fromisoformat(p.stem): p.read_text() for p in folder.glob("????-??-??.md")}


def test_every_row_holds_together_and_can_be_looked_up_where_it_was_read() -> None:
    """Its page has the link, and a line for each figure with where it stands and its words:
    ``| TSM | debt | 1,032,988 | page F-5 | "Bonds payable" ... |``."""
    pages = _pages()
    for cik, a in ACCOUNTS.items():
        assert problems(cik, a) == [], a.symbol
        page = pages.get(a.read, "")
        assert a.link in page, f"{a.symbol}: no link on the page of {a.read}"
        for key, called in FIGURES.items():
            if (value := getattr(a, key)) is None:
                continue
            line = re.search(
                rf"^\| {re.escape(a.symbol)} \| {called} \| ([^|]+)\|(.+)$", page, re.M
            )
            assert line, f"{a.symbol}: no line for {called}"
            assert float(line[1].replace(",", "")) == pytest.approx(value, rel=1e-6), a.symbol
            where, _, words = line[2].partition("|")
            assert where.strip() and words.strip(" |"), f"{a.symbol}: {called} without its words"


def test_each_figure_a_row_must_give_is_one_it_has() -> None:
    assert set(FIGURES) <= {f.name for f in fields(Accounts)}
    assert len({a.symbol for a in ACCOUNTS.values()}) == len(ACCOUNTS)


def test_one_currency_has_one_rate_a_day() -> None:
    """Rows are written by hand: a rate of another day or currency would stand out here."""
    rates: dict[tuple[str, date], set[tuple[float, float | None]]] = {}
    for a in ACCOUNTS.values():
        rates.setdefault((a.currency, a.end), set()).add((a.per_dollar, a.per_dollar_ecb))
    assert not {day: r for day, r in rates.items() if len(r) > 1}


def test_what_the_rows_say_a_us_share_stands_for() -> None:
    """The figure that is worst to get wrong, once more: Taiwan Semiconductor at one for one
    would be worth five times too much."""
    others = {a.symbol: a.per_us_share for a in ACCOUNTS.values() if a.per_us_share != 1}
    assert others == {
        "ASX": 2,
        "BABA": 8,
        "BHP": 2,
        "GMAB": 0.1,
        "GSK": 2,
        "HLN": 2,
        "ONC": 13,
        "RYAAY": 2,
        "SIMO": 4,
        "SNY": 0.5,
        "TS": 2,
        "TSM": 5,
        "UMC": 5,
    }
