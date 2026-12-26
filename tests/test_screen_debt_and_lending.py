"""v11: debt the way REITs and homebuilders file it, interest expense as a check,
lending income as impure income, and mortgage REITs as lenders.

The fixtures are the companies' own XBRL facts as SEC's frames API served
them for 2026 (values in USD; market caps as the 2026-10-05 screen read them).
Each was a pass under v10.
"""

from __future__ import annotations

from datetime import date, timedelta
from typing import Any

import pytest
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncEngine

from halal_trader.compliance.aaoifi import Fundamentals, ScreenResult, screen
from halal_trader.compliance.plain import read
from halal_trader.compliance.runner import debt_of, interest_of, long_term, run_screen
from halal_trader.compliance.sec import Company, Fact
from halal_trader.compliance.untagged_debt import GOOD_FOR, UNTAGGED, untagged

B = 1e9


def _debt(facts: dict[str, float]) -> float | None:
    return debt_of(facts.get)[0]


@pytest.mark.parametrize(
    ("facts", "expected"),
    [
        # KRC: only SecuredDebt + UnsecuredDebt. v10 read 0.
        ({"SecuredDebt": 0.591 * B, "UnsecuredDebt": 3.998 * B}, 4.589 * B),
        # SLG: secured mortgages, senior notes and its revolver, plus finance leases.
        (
            {
                "SecuredDebt": 2.492 * B,
                "SeniorNotes": 1.143 * B,
                "LineOfCredit": 0.814 * B,
                "FinanceLeaseLiability": 0.109 * B,
            },
            4.558 * B,
        ),
        # NNN: NotesPayable + LoansPayable (a term loan).
        ({"NotesPayable": 4.476 * B, "LoansPayable": 0.497 * B}, 4.973 * B),
        # SM: SeniorNotes is the total of SeniorLongTermNotes + SeniorNotesCurrent:
        # synonyms within a kind are not added.
        (
            {
                "SeniorNotes": 7.036 * B,
                "SeniorLongTermNotes": 6.620 * B,
                "SeniorNotesCurrent": 0.416 * B,
            },
            7.036 * B,
        ),
        # KBH: one total, NotesAndLoansPayable.
        ({"NotesAndLoansPayable": 1.969 * B}, 1.969 * B),
        # OPEN: asset-backed credit lines and a convertible.
        ({"LongTermLineOfCredit": 1.071 * B, "ConvertibleDebtCurrent": 0.194 * B}, 1.265 * B),
        # FR: the filed total (DebtInstrumentCarryingAmount) beats the parts it is made of;
        # the two readings are never added.
        (
            {
                "DebtInstrumentCarryingAmount": 2.581 * B,
                "UnsecuredDebt": 1.440 * B,
                "OtherLongTermDebt": 0.993 * B,
                "LineOfCredit": 0.123 * B,
                "SecuredDebt": 0.009 * B,
            },
            2.581 * B,
        ),
        # MAA: NotesPayable already includes the secured debt; the kinds overstate by it
        # (+6%), which errs strict.
        (
            {"NotesPayable": 5.657 * B, "UnsecuredDebt": 5.296 * B, "SecuredDebt": 0.360 * B},
            6.017 * B,
        ),
        # CNH: DebtAndCapitalLeaseObligations, a total v10 did not read.
        ({"DebtAndCapitalLeaseObligations": 25.966 * B, "OtherLongTermDebt": 1.3 * B}, 25.966 * B),
        # MIR: a term loan under the filed totals, convertibles on a line of their own.
        # Larger than those totals, so not inside them; v16 read them alone (0.758).
        (
            {
                "DebtInstrumentCarryingAmount": 0.450 * B,
                "LongTermDebtNoncurrent": 0.444 * B,
                "ConvertibleDebtNoncurrent": 0.758 * B,
            },
            1.208 * B,
        ),
        # Convertibles no larger than the filed total may be part of it: not added.
        ({"LongTermDebt": 0.9 * B, "ConvertibleDebt": 0.758 * B}, 0.9 * B),
        # DDS: unsecured notes and subordinated debentures. v16 read 0.
        (
            {
                "OtherLongTermDebtNoncurrent": 0.146 * B,
                "UnsecuredDebtCurrent": 0.080 * B,
                "JuniorSubordinatedDebentureOwedToUnconsolidatedSubsidiaryTrustNoncurrent": 0.2 * B,
            },
            0.426 * B,
        ),
        # OVV: finance leases only as their noncurrent part. 30.001% of its market value
        # with them, 29.1% without.
        (
            {
                "DebtInstrumentCarryingAmount": 3.608 * B,
                "FinanceLeaseLiabilityNoncurrent": 0.110 * B,
            },
            3.718 * B,
        ),
        # KNX: the parts are inside the total it files, and are not added to it.
        (
            {
                "LongTermDebt": 1.1 * B,
                "DebtAndCapitalLeaseObligations": 2.305 * B,
                "FinanceLeaseLiabilityCurrent": 0.104 * B,
                "FinanceLeaseLiabilityNoncurrent": 0.508 * B,
            },
            2.305 * B,
        ),
        # Both parts and the one figure for them: once.
        (
            {
                "LongTermDebt": 1.0 * B,
                "FinanceLeaseLiability": 0.10 * B,
                "FinanceLeaseLiabilityCurrent": 0.02 * B,
                "FinanceLeaseLiabilityNoncurrent": 0.08 * B,
            },
            1.10 * B,
        ),
        # JLL: lines that pay for the mortgages it is about to sell.
        (
            {"DebtInstrumentCarryingAmount": 1.363 * B, "WarehouseAgreementBorrowings": 1.048 * B},
            2.411 * B,
        ),
        # AKAM: convertible notes, noncurrent + current.
        (
            {
                "ConvertibleLongTermNotesPayable": 5.857 * B,
                "ConvertibleNotesPayableCurrent": 1.706 * B,
            },
            7.563 * B,
        ),
    ],
)
def test_debt_reads_every_kind_without_adding_synonyms(
    facts: dict[str, float], expected: float
) -> None:
    assert _debt(facts) == pytest.approx(expected)


def test_debt_is_none_only_when_no_debt_concept_is_filed() -> None:
    assert _debt({}) is None
    assert _debt({"FinanceLeaseLiability": 1.0}) == 1.0
    debt, readings = debt_of({"LongTermDebt": 10.0, "SecuredDebt": 4.0, "SeniorNotes": 9.0}.get)
    assert debt == 13.0  # the kinds (4 + 9) beat the filed total (10)
    assert readings == {"debt_from_totals": 10.0, "debt_from_kinds": 13.0, "debt_extras": None}


BONDS = "AvailableForSaleSecuritiesDebtSecurities"


@pytest.mark.parametrize(
    ("facts", "after"),
    [
        # MU, 3 December 2026: a line of its own.
        ({"AvailableForSaleSecuritiesDebtSecuritiesNoncurrent": 47.729 * B}, 47.729 * B),
        # INSP: every bond, and those due within a year.
        ({BONDS: 0.262 * B, f"{BONDS}Current": 0.137 * B}, 0.125 * B),
        # AGX: $529M of Treasury notes beside $222M of bank deposits, 32.9% of its market
        # value with its cash. Taking the deposits off the notes read 26.7%.
        ({BONDS: 0.529 * B, "ShortTermInvestments": 0.222 * B}, 0.529 * B),
        # The same where the bonds are the smaller: its own total says they are apart.
        ({BONDS: 0.2 * B, "ShortTermInvestments": 0.3 * B, "Investments": 0.5 * B}, 0.2 * B),
        # BIO: its bonds are among its short-term investments.
        ({BONDS: 1.100 * B, "ShortTermInvestments": 1.199 * B}, 0.0),
        # And $6B of another company's shares, not interest-bearing.
        ({"LongTermInvestments": 6.273 * B}, None),
    ],
)
def test_bonds_due_after_a_year_are_found_however_they_are_filed(
    facts: dict[str, float], after: float | None
) -> None:
    got = long_term(facts.get)
    assert got == (after if after is None else pytest.approx(after))


Y25 = date(2025, 12, 31)


def _y(val: float, end: date = Y25) -> Fact:
    return Fact(val, end, "a")


def test_interest_is_read_under_the_name_it_is_filed_under() -> None:
    # Varonis, 2025: "Interest on bank deposits and other", 8.0% of its sales.
    assert interest_of([None], [None, _y(49.946)], [], paid=7.7, year=Y25) == (49.946, None)
    # A company that uses the usual name is read there, whatever else it files.
    assert interest_of([_y(10.0)], [_y(99.0)], [_y(99.0)], year=Y25) == (10.0, None)
    # Reported as nothing: nothing, not an estimate.
    assert interest_of([_y(0.0)], [], [], expected=9.0, year=Y25) == (0.0, None)
    # A loss on investments says nothing of the interest.
    assert interest_of([], [_y(-5.0)], [], year=Y25) == (None, None)


def test_a_name_that_holds_a_part_of_the_interest_is_not_taken_for_the_whole() -> None:
    """ImmunityBio, 2025: $2.7M under "interest and other", $4.0M of gains on bonds until
    they were repaid under another name; 5.7% of its sales together, 2.4% alone."""
    assert interest_of([], [_y(2.69)], [], expected=16.7, year=Y25) == (None, 2.69)
    # One line that holds it all is less than expected too, where cash grew and rates fell.
    assert interest_of([], [_y(190.6)], [], expected=271.0, year=Y25) == (190.6, None)  # SNOW
    assert interest_of([], [_y(24.0)], [], expected=48.4, year=Y25) == (24.0, None)  # AGX


def test_interest_of_another_year_than_the_sales_is_not_read() -> None:
    """Lantheus filed 2024's under one name and 2025's under another: $36.8M of an old
    year stood over a new year's sales."""
    old, new = _y(36.8, date(2024, 12, 31)), _y(23.391)
    assert interest_of([old, new], [], [], year=Y25) == (23.391, None)
    assert interest_of([old], [], [], year=Y25) == (None, None)
    # A year of 52 or 53 weeks ends a few days off.
    assert interest_of([_y(5.0, date(2025, 12, 27))], [], [], year=Y25) == (5.0, None)


def test_a_net_line_is_all_it_earned_only_where_it_paid_nothing() -> None:
    assert interest_of([], [], [_y(24.83)], year=Y25) == (24.83, None)  # SITM: no debt then
    assert interest_of([], [], [_y(24.83)], paid=0.0, year=Y25) == (24.83, None)
    # So small beside its cash that it cannot be all: a floor.
    assert interest_of([], [], [_y(2.0)], expected=16.7, year=Y25) == (None, 2.0)
    assert interest_of([], [], [_y(30.0)], paid=10.0, year=Y25) == (None, 40.0)
    # Littelfuse files what it paid there without its minus sign.
    assert interest_of([], [], [_y(26.3)], paid=35.0, year=Y25) == (None, None)
    assert interest_of([], [], [_y(-12.0)], paid=35.0, year=Y25) == (None, None)


class Filer:
    """SEC as it serves one company: its last balance sheets and years, by frame.

    ``sheets``: the end of a quarter -> what its balance sheet of that day holds. ``years``:
    the end of a fiscal year -> its figures. ``filed``: accession -> day; like the real
    client's it is known only once the company's submissions have been read."""

    def __init__(
        self,
        sheets: dict[date, dict[str, float]],
        years: dict[date, dict[str, float]],
        *,
        cik: int = 77,
        shares: float = 1e8,
        filed: dict[str, date] | None = None,
    ) -> None:
        self.sheets, self.years, self.cik, self.shares = sheets, years, cik, shares
        self.days, self.known = filed or {}, False

    async def companies(self) -> dict[str, Company]:
        return {"CO": Company(self.cik, "CO", "CO INC")}

    async def sic(self, cik: int) -> tuple[int | None, str]:
        self.known = True
        return 3559, "Special industry machinery"

    async def foreign_filer(self, cik: int) -> bool:
        return False

    async def text(self, url: str) -> str | None:
        return None

    def filed(self, accn: str) -> date | None:
        return self.days.get(accn) if self.known else None

    async def frame(self, taxonomy: str, concept: str, unit: str, period: str) -> dict[int, Fact]:
        instant = period.endswith("I")
        for end, facts in (self.sheets if instant else self.years).items():
            quarter = f"CY{end.year}Q{(end.month - 1) // 3 + 1}I"
            if period != (quarter if instant else f"CY{end.year}"):
                continue
            if concept == "EntityCommonStockSharesOutstanding":
                return {self.cik: Fact(self.shares, end, end.isoformat())}
            if concept in facts:
                return {self.cik: Fact(facts[concept], end, end.isoformat())}
        return {}


SEPT, DEC = date(2026, 9, 30), date(2026, 12, 22)
CASH = "CashAndCashEquivalentsAtCarryingValue"


async def _screened(engine: AsyncEngine, sec: Filer, as_of: date = DEC) -> ScreenResult:
    """One company of $10B in market value (100M shares at $100), through a whole run."""
    async with engine.begin() as conn:
        await conn.execute(
            text(
                "INSERT INTO daily_bars (symbol, day, adjustment, open, high, low, close, "
                "volume, fetched_at) VALUES ('CO', :d, 'raw', 100, 100, 100, 100, 1, now()) "
                "ON CONFLICT DO NOTHING"
            ),
            {"d": as_of},
        )
    (r,) = await run_screen(sec, engine, ["CO"], as_of)  # type: ignore[arg-type]
    return r


async def _metrics(engine: AsyncEngine) -> dict[str, Any]:
    async with engine.connect() as conn:
        row = await conn.execute(
            text("SELECT metrics FROM halal_screen_results ORDER BY as_of DESC LIMIT 1")
        )
        return dict(row.scalar_one())


async def test_a_run_counts_the_bonds_due_after_a_year(engine: AsyncEngine) -> None:
    sheet = {CASH: 1.0 * B, f"{BONDS}Current": 0.9 * B, f"{BONDS}Noncurrent": 1.2 * B}
    r = await _screened(engine, Filer({SEPT: sheet}, {Y25: {"Revenues": 9.0 * B}}))
    assert r.verdict == "not_halal" and r.metrics["cash_ratio"] == pytest.approx(0.31)
    m = await _metrics(engine)
    assert (m["cash_and_securities"], m["long_term_securities"]) == (1.9 * B, 1.2 * B)


async def test_a_run_reads_the_interest_of_the_year_the_sales_are_of(engine: AsyncEngine) -> None:
    years = {
        date(2024, 12, 31): {"InvestmentIncomeInterest": 0.0368 * B, "Revenues": 0.6 * B},
        Y25: {"InterestIncomeOther": 0.0234 * B, "Revenues": 0.7 * B},
    }
    r = await _screened(engine, Filer({SEPT: {CASH: 0.1 * B}}, years))
    assert r.metrics["impure_income_ratio"] == pytest.approx(0.0234 / 0.7)
    assert r.verdict == "halal" or "nobody has read" in r.reasons[0]  # not 5.3%, and no guess
    assert r.metrics["impure_income_estimated"] == 0.0


async def test_a_run_adds_what_was_paid_to_what_was_left(engine: AsyncEngine) -> None:
    year = {
        "Revenues": 3.474 * B,
        "InterestIncomeExpenseNonoperatingNet": 0.077 * B,
        "InterestExpense": 0.045 * B,
    }
    r = await _screened(engine, Filer({SEPT: {CASH: 0.125 * B}}, {Y25: year}))
    assert r.metrics["impure_income_ratio"] == pytest.approx(0.122 / 3.474)
    assert r.metrics["impure_income_estimated"] == 1.0


async def test_a_run_doubts_a_figure_far_below_what_the_years_cash_earns(
    engine: AsyncEngine,
) -> None:
    """$2.7M on $240M through the year, of $113M in sales: a part of it, so the estimate."""
    year = {"Revenues": 0.113 * B, "InterestAndOtherIncome": 0.0027 * B}
    sheets = {SEPT: {CASH: 0.02 * B}, Y25: {CASH: 0.24 * B}}
    r = await _screened(engine, Filer(sheets, {Y25: year}))
    assert r.verdict == "not_halal"
    assert r.metrics["impure_income_ratio"] == pytest.approx(0.012 / 0.113)


async def test_interest_under_a_lenders_name_is_its_own_where_it_lends_nothing(
    engine: AsyncEngine,
) -> None:
    """Credo: $31.3M on $1,335M of sales, 2.3%. Taken for lending, with an estimate on its
    cash added, it read 7.7%."""
    year = {"Revenues": 1.335 * B, "InterestIncomeOperating": 0.0313 * B}
    sheets = {SEPT: {CASH: 1.4 * B}}
    r = await _screened(engine, Filer(sheets, {Y25: year}))
    assert r.metrics["impure_income_ratio"] == pytest.approx(0.0313 / 1.335)
    assert r.metrics["impure_income_estimated"] == 0.0
    # With loans on its balance sheet it is what the loans earn, and the cash earns too.
    lends = {SEPT: {CASH: 1.4 * B, "NotesReceivableNet": 0.5 * B}}
    r = await _screened(engine, Filer(lends, {Y25: year}), DEC + timedelta(days=1))
    assert r.metrics["impure_income_ratio"] == pytest.approx((0.0313 + 0.07) / 1.335)


async def test_a_filing_counts_only_once_it_is_in(engine: AsyncEngine) -> None:
    """Also at a quarter's end that is past: 30 September was filed on 29 October, and a
    screen of 5 October made again today must not know it."""
    june = date(2026, 6, 30)
    sheets = {SEPT: {CASH: 0.9 * B}, june: {CASH: 0.2 * B}, date(2026, 12, 3): {CASH: 2.0 * B}}
    filed = {"2026-09-30": date(2026, 10, 29), "2026-12-03": date(2026, 12, 18)}

    async def ratio(as_of: date) -> float | None:
        sec = Filer(sheets, {Y25: {"Revenues": 9.0 * B}}, filed=filed)
        return (await _screened(engine, sec, as_of)).metrics["cash_ratio"]

    assert await ratio(date(2026, 10, 5)) == pytest.approx(0.02)
    assert await ratio(date(2026, 10, 29)) == pytest.approx(0.09)
    assert await ratio(date(2026, 12, 17)) == pytest.approx(0.09)
    assert await ratio(date(2026, 12, 18)) == pytest.approx(0.20)


PAG, LQDA = 1019849, 1819576


async def test_borrowing_that_no_tag_carries_is_added_from_the_report(engine: AsyncEngine) -> None:
    """Every screen until v17 passed Penske: its interest bill hinted at more debt, and
    the tags explained just over half of it, which was enough."""
    sheet = {CASH: 0.068 * B, "LongTermDebt": 2.367 * B}
    year = {"Revenues": 31.8 * B, "InterestExpense": 0.274 * B}
    sec = Filer({SEPT: sheet}, {Y25: year}, cik=PAG, shares=1.0686e8)
    r = await _screened(engine, sec, date(2026, 12, 23))
    assert r.verdict == "not_halal" and r.metrics["debt_ratio"] == pytest.approx(0.6204, abs=1e-4)
    m = await _metrics(engine)
    assert m["debt_untagged"] == 4_262.0e6
    assert read("not_halal", r.reasons, m).why == (
        "Debt: 62.0% of its market value, with the loans on its stock of cars. The limit is 30%."
    )
    # A day before that quarter was filed it is the sum of the year before.
    r = await _screened(engine, sec, date(2026, 10, 28))
    assert r.metrics["debt_ratio"] == pytest.approx((2.367 + 4.0943) / 10.686, abs=1e-4)


async def test_a_sum_read_by_hand_is_good_until_the_next_report_is_out(engine: AsyncEngine) -> None:
    """Liquidia passes with its sum (6% of its value), and on an old one it must not."""
    last = UNTAGGED[LQDA][-1].end + GOOD_FOR
    for day, verdict in ((last, "halal"), (last + timedelta(days=1), "doubtful")):
        sheet = {CASH: 0.1 * B}
        year = {date(2027, 12, 31): {"Revenues": 1.0 * B}, Y25: {"Revenues": 1.0 * B}}
        r = await _screened(engine, Filer({SEPT: sheet}, year, cik=LQDA), day)
        assert r.metrics["debt_ratio"] == pytest.approx(0.0162, abs=1e-4)
        assert r.verdict == verdict
    assert any("do not tag (last read for 2026-09-30)" in x for x in r.reasons)


@pytest.mark.parametrize("cik", UNTAGGED)
def test_each_sum_read_by_hand_says_where_it_comes_from(cik: int) -> None:
    sums = UNTAGGED[cik]
    assert [b.filed for b in sums] == sorted(b.filed for b in sums)
    for b in sums:
        assert b.usd > 1e8 and b.end < b.filed < b.end + timedelta(days=100)
        assert b.what[0].islower() and not b.what.endswith(".")
        assert untagged(cik, b.filed) is b
    assert untagged(cik, sums[0].filed - timedelta(days=1)) is None


def _f(**kw: object) -> Fundamentals:
    base: dict[str, object] = dict(
        symbol="CO",
        sic=4991,
        shares_outstanding=1e9,
        price=9.91,  # AES: market cap 9.9B
        interest_bearing_debt=0.735 * B,  # its finance leases: all the standard tags hold
        cash_and_securities=1.0 * B,
        interest_income=0.05 * B,
        revenue=12.0 * B,
    )
    base.update(kw)
    return Fundamentals(**base)  # type: ignore[arg-type]


def test_interest_expense_implying_far_more_debt_than_the_tags_is_doubtful() -> None:
    aes = screen(_f(interest_expense=1.407 * B))  # ~$23B of debt at 6%: 237% of the cap
    assert aes.verdict == "doubtful"
    assert "interest expense implies" in aes.reasons[0]
    assert aes.metrics["implied_debt_ratio"] == pytest.approx(1.407 / 0.06 / 9.91)
    # A company whose tags explain its interest bill passes as before.
    assert screen(_f(interest_expense=0.02 * B)).verdict == "halal"
    assert (
        screen(_f(interest_expense=0.2 * B, interest_bearing_debt=2.0 * B)).verdict == "halal"
    )  # implies 3.3B (34%); 2.0B read explains over half; the 20% ratio stands


def test_lending_income_counts_as_interest_income() -> None:
    # STWD without its balance sheet: 82% of revenue is commercial-loan interest.
    r = screen(_f(sic=6798, interest_income=None, lender_income=1.519 * B, revenue=1.844 * B))
    assert r.verdict == "not_halal" and "interest income / revenue" in r.reasons[0]
    assert r.metrics["lender_income_ratio"] == pytest.approx(1.519 / 1.844)


def test_a_reit_holding_mostly_loans_is_a_lender() -> None:
    stwd = screen(_f(sic=6798, loans_receivable=22.03 * B, total_assets=61.05 * B))
    assert stwd.verdict == "not_halal"
    assert "mortgage REIT" in stwd.reasons[0] and stwd.reasons[0].startswith("business activity")
    # An equity REIT's mezzanine loans are a few percent of assets: no activity failure.
    slg = screen(_f(sic=6798, loans_receivable=0.12 * B, total_assets=11.76 * B))
    assert slg.verdict == "halal"
    # Only REITs: a manufacturer's financing receivables face the ratios instead.
    assert screen(_f(sic=3523, loans_receivable=30 * B, total_assets=40 * B)).verdict == "halal"


def test_an_implausible_share_count_is_doubtful_not_a_ratio_failure() -> None:
    # MCD: 711 diluted shares (millions, unscaled) x $290 = a $0.2M market cap.
    mcd = screen(_f(sic=5812, shares_outstanding=711.0, price=290.0, interest_bearing_debt=40 * B))
    assert mcd.verdict == "doubtful"
    assert "mis-scaled" in mcd.reasons[-1]
    # A heavily indebted but real company still fails on the ratio.
    assert screen(_f(interest_bearing_debt=30 * B)).verdict == "not_halal"


# ── end to end, through the frames ─────────────────────────────────────────

END = date(2026, 6, 30)
# symbol -> (cik, sic, price, shares, instant facts, annual facts)
FILERS: dict[str, tuple[int, int, float, float, dict[str, float], dict[str, float]]] = {
    "KRC": (
        1025996,
        6798,
        3.8,
        1e9,
        {"SecuredDebt": 0.591 * B, "UnsecuredDebt": 3.998 * B, "Assets": 10.77 * B},
        {"Revenues": 1.1 * B, "InterestExpenseNonoperating": 0.126 * B},
    ),
    "LOANS": (  # Starwood Property Trust's figures; it is excluded by name since v16
        9_999_001,
        6798,
        5.9,
        1e9,
        {
            "SecuredDebt": 14.0 * B,
            "UnsecuredDebt": 4.883 * B,
            "MortgageLoansOnRealEstate": 22.03 * B,
            "NotesReceivableNet": 19.82 * B,
            "Assets": 61.05 * B,
        },
        {"Revenues": 1.844 * B, "InterestAndFeeIncomeLoansCommercial": 1.519 * B},
    ),
    "AES": (
        874761,
        4991,
        9.91,
        1e9,
        {"FinanceLeaseLiability": 0.735 * B},
        {"Revenues": 12.0 * B, "InterestExpense": 1.407 * B, "InterestPaidNet": 1.21 * B},
    ),
    "CAH": (
        721371,
        5122,
        35.5,
        1e9,
        {"DebtAndCapitalLeaseObligations": 8.886 * B, "ReceivablesNetCurrent": 18.0 * B},
        {"Revenues": 220.0 * B},
    ),
    "CLEAN": (  # debt-free, with a small interest bill (finance leases)
        865752,
        2086,
        32.0,
        1e9,
        {},
        {"Revenues": 8.0 * B, "InterestPaidNet": 0.005 * B},
    ),
}


class FrameSec:
    async def companies(self) -> dict[str, Company]:
        return {s: Company(cik, s, s) for s, (cik, *_) in FILERS.items()}

    async def sic(self, cik: int) -> tuple[int | None, str]:
        sic = next(s for c, s, *_ in FILERS.values() if c == cik)
        return sic, f"SIC {sic}"

    async def foreign_filer(self, cik: int) -> bool:
        return False

    def filed(self, accn: str) -> date | None:
        return None

    async def frame(self, taxonomy: str, concept: str, unit: str, period: str) -> dict[int, Fact]:
        out: dict[int, Fact] = {}
        if unit not in ("USD", "shares"):
            return out
        for cik, _, _, shares, instant, annual in FILERS.values():
            if period.endswith("I"):
                if concept == "EntityCommonStockSharesOutstanding":
                    out[cik] = Fact(shares, END, "a")
                elif concept == "CashAndCashEquivalentsAtCarryingValue":
                    out[cik] = Fact(0.1 * B, END, "a")
                elif concept in instant:
                    out[cik] = Fact(instant[concept], END, "a")
            elif period == "CY2025" and concept in annual:
                out[cik] = Fact(annual[concept], date(2025, 12, 31), "a")
        return out


async def test_v10_passes_that_the_new_reads_catch(engine: AsyncEngine) -> None:
    async with engine.begin() as conn:
        await conn.execute(
            text(
                "INSERT INTO daily_bars (symbol, day, adjustment, open, high, low, close, "
                "volume, fetched_at) VALUES (:s, '2026-10-02', 'raw', :p, :p, :p, :p, 1, now())"
            ),
            [{"s": s, "p": p} for s, (_, _, p, *_) in FILERS.items()],
        )

    results = await run_screen(FrameSec(), engine, list(FILERS), date(2026, 10, 5))  # type: ignore[arg-type]
    by = {r.symbol: r for r in results}

    assert by["KRC"].verdict == "not_halal"
    assert by["KRC"].metrics["debt_ratio"] == pytest.approx(4.589 / 3.8)  # 121%, not 0%
    assert by["LOANS"].verdict == "not_halal" and "mortgage REIT" in by["LOANS"].reasons[0]
    assert by["AES"].verdict == "doubtful" and "interest expense" in by["AES"].reasons[0]
    assert by["CAH"].metrics["receivables_ratio"] == pytest.approx(18.0 / 35.5)
    assert by["CAH"].verdict == "not_halal"  # 51% receivables; v10 read none
    assert by["CLEAN"].verdict == "halal"

    async with engine.connect() as conn:
        metrics = (
            await conn.execute(
                text("SELECT metrics FROM halal_screen_results WHERE symbol = 'KRC'")
            )
        ).scalar_one()
    assert metrics["debt_from_kinds"] == pytest.approx(4.589 * B)
    assert metrics["interest_expense"] == pytest.approx(0.126 * B)
