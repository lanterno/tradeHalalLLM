"""Gather fundamentals from SEC and the price store, screen, persist.

One screening run = one ``as_of`` date. Results go to
``halal_screen_results`` keyed (as_of, symbol, method), so every run is
kept: the screening history is point-in-time, and a backtest can ask what
the screen said on a given day instead of using today's verdicts on
yesterday's data. A re-screen under a newer method adds rows beside the old
ones (an order that cited a screen can still be audited against what it
said); readers take the newest method through the ``halal_screen_current``
view. Re-running the same method for the same date replaces its own rows.

A foreign company is not read from these concepts at all, but from a row somebody wrote
from its annual report (``_foreign``, compliance/foreign.py).

Concept choices (each a judgment call, recorded here):

* interest-bearing debt is read two ways and the larger wins (``debt_of``):
  - **filed totals**: LongTermDebt; LongTermDebtNoncurrent + Current;
    LongTermDebtAndCapitalLeaseObligationsIncludingCurrentMaturities;
    LongTermDebtAndCapitalLeaseObligations + its Current part; the
    noncurrent figure + DebtCurrent; DebtAndCapitalLeaseObligations;
    DebtLongtermAndShorttermCombinedAmount; DebtInstrumentCarryingAmount;
    NotesAndLoansPayable. Filers pick one family: CVX files only the
    IncludingCurrentMaturities total, and before v3 its $37B of debt read as
    its $0.4B of short-term borrowings. Convertible notes larger than that
    total cannot be inside it and are added (Mirion: a $0.45B loan beside
    $0.76B of convertibles).
  - **the sum of six kinds of borrowing**, each read as the largest of its
    synonyms (``DEBT_KINDS``): notes, secured debt, credit lines, convertibles,
    subordinated debt and loans, a noncurrent tag added to its current one.
    REITs and homebuilders file their debt only this way: KRC as SecuredDebt +
    UnsecuredDebt, BXP as SeniorNotes + SecuredDebt, NNN as NotesPayable +
    LoansPayable. Before v11 none of these were read, and 98 of 467 passes on
    2026-10-05 read as debt-free.
  Synonyms within a kind are not added (MAA files the same notes as
  NotesPayable and UnsecuredDebt), kinds are, and the two readings are never
  added to each other. Where a filer tags one borrowing under two kinds the
  sum overstates (MAA's NotesPayable includes its $0.36B secured debt: +6%);
  the error is always upward, which the strict option accepts.
  ShortTermBorrowings, CommercialPaper, WarehouseAgreementBorrowings and
  FinanceLeaseLiability are added on top; where that last is filed only in
  parts, the parts, unless the total holds them. Operating leases are
  excluded (not borrowing).
  A company that tags none of it reads as debt-free, and is then held to its
  interest expense (InterestExpense, InterestExpenseNonoperating,
  InterestExpenseDebt, InterestPaidNet; the largest): debt implied at 6%
  over the limit, with the tags explaining under half, is doubtful
  (aaoifi.IMPLIED_RATE). AES files ~$20B of debt under its own elements.
  Borrowing that no tag carries at all (a car dealer's loans on its stock of
  cars, royalties sold for cash) is added from the company's report where it
  matters (compliance/untagged_debt.py).
* cash and interest-bearing securities = CashAndCashEquivalentsAtCarryingValue
  (else CashCashEquivalentsRestrictedCashAndRestrictedCashEquivalents, which
  is larger, so strict, else Cash) plus the largest of ``_SECURITIES``
  (companies often tag the same holding under more than one, so they are not
  summed), plus what falls due after a year (``long_term``): bonds and
  deposits count whatever their term (AAOIFI 3/4/3). Until v17 only the first
  two were read: Micron's $48B of long-term bonds, two fifths of what it
  holds, were not.
* interest income (``interest_of``), of the same fiscal year as the revenue =
  InvestmentIncomeInterest, else InterestIncomeOther, else
  InvestmentIncomeInterestAndDividend, else the largest of the names it is
  filed under when it is filed under none of these (``_INTEREST_WIDER``).
  Where that is far below what the cash and bonds of the year would earn, or
  only a line net of interest paid is filed, it is the least it can have been,
  and the estimate (aaoifi.py) stands when larger. Plus lending income, the
  largest of InterestAndDividendIncomeOperating, InterestAndFeeIncomeLoans-
  AndLeases (and its Commercial, Consumer and RealEstate parts), Interest-
  IncomeOperating, InterestIncomeSecuritiesMortgageBacked and Financial-
  ServicesRevenue: 82% of STWD's revenue is InterestAndFeeIncomeLoans-
  Commercial, which v10 did not read. Revenue = Revenues, else Revenue-
  FromContractWithCustomerExcludingAssessedTax, else the Including variant,
  else SalesRevenueNet, the first of them that has the latest fiscal year. A
  year or a quarter that ended just now counts from the day its report is
  filed (``_annual``, ``_instant``).
* loans held = the largest of MortgageLoansOnRealEstate, LoansAndLeases-
  ReceivableNetReportedAmount, FinancingReceivableExcludingAccruedInterest-
  AfterAllowanceForCreditLoss and NotesReceivableNet, against Assets: a REIT
  (SIC 6798) whose assets are mostly loans is a lender.
* receivables = the largest of AccountsReceivableNetCurrent,
  ReceivablesNetCurrent (CAH and MCK file only this) and
  AccountsNotesAndLoansReceivableNetCurrent. Unreported still counts as
  none: the 49% test rarely binds, and an absent tag on a REIT or a
  software company is usually a real absence.
* price = the latest raw close in daily_bars (run `halal-trader data
  backfill` first). Shares = dei EntityCommonStockSharesOutstanding, else
  diluted weighted-average shares: multi-class filers (GOOG, META) report
  dei shares per class only, which the frames API leaves out. Average
  price = the mean of the last 36 month-end closes, split- and
  dividend-adjusted (needs at least 12) and then put back on the share
  basis of ``as_of`` (adjusted closes also carry every later split).
  Market cap = shares x the average price, else x the price. Adjusting
  for dividends within the window lowers past prices a little, so the
  average understates market cap and errs strict.
* splits after a share count was filed: the price is today's, the count is
  as of its filing, so each count is put on the price's basis
  (``corporate_actions``, ``rescale``). A split shows in the stored bars as
  a one-session jump in raw / adjusted close (adjusted bars carry every
  split up to the day they were fetched), and that jump is the split ratio:
  APH's 2:1 of 2026-09-03 and MNST's of 2026-08-11 halved their market caps
  until v11, and KLAC's pre-split diluted count won the mis-scale guard
  against its post-split cover page. A count is rescaled by the splits
  after it was known: the cover page's count from its own date, the
  financial statements' counts from the filing date (SEC.filed), since a
  filing issued after a split restates them (KLAC's 10-K restated its
  2025 balance-sheet count ten-fold). When the filing date is unknown only
  reverse splits apply (fewer shares: strict). A jump that is no split
  ratio (a spin-off, a large special dividend) leaves the count unknown
  and the verdict doubtful until the next filing. An adjusted series that
  jumps by a split ratio together with the raw one was fetched before the
  split and never re-adjusted: its average mixes share bases, so that name
  falls back to the spot price.
"""

from __future__ import annotations

import json
import logging
import re
from collections import Counter
from collections.abc import Callable, Collection, Iterable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from datetime import date, timedelta
from typing import TYPE_CHECKING

from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncEngine

from halal_trader.compliance.aaoifi import (
    ESTIMATED_YIELD,
    IMPLAUSIBLE_RATIO,
    Fundamentals,
    ScreenResult,
    screen,
)
from halal_trader.compliance.foreign import (
    ACCOUNTS,
    NO_RECORD,
    Accounts,
    accounts_at,
    hold_back,
    interest_income,
    jumped,
)
from halal_trader.compliance.sec import Company, Fact, SecClient, SecUnavailable
from halal_trader.compliance.securities import DEPOSITARY_10K, kind_of
from halal_trader.compliance.successors import lineage
from halal_trader.compliance.untagged_debt import untagged
from halal_trader.core.num import to_float
from halal_trader.data.store import BENCHMARKS, last_closes

if TYPE_CHECKING:
    from halal_trader.compliance.boards import Boards
    from halal_trader.compliance.index_veto import Peer

logger = logging.getLogger(__name__)

SUBMISSIONS_UNAVAILABLE = "SEC submissions record unavailable"
# A run tolerates this many companies whose submissions record EDGAR would
# not serve (each screened doubtful); beyond it the run aborts instead.
MAX_FAILED_NAMES = 5
MAX_FAILED_SHARE = 0.02

# v2: 36-month average market cap; REITs and royalties face the ratios.
# v3: every debt-concept family, and fallbacks for shares, cash and revenue.
# v4: a foreign issuer (20-F/40-F) never passes on ratios: its ADR ratio is unknown.
# v5: a share count the diluted count says is mis-scaled gives way to the smaller.
# v6: the 36-month average no longer carries splits made after the screen date.
# v7: the strict option -- S&P's activity exclusions and receivables test on top
#     of AAOIFI, and an index Shariah board's exclusion as a veto.
# v8: the veto recognises holdings named in fund-administrator style.
# v9: unreported interest income is estimated (cash and securities x 5%), not zero.
# v10: a successor registrant reads its predecessor's facts; two fallback tags.
# v11: debt read from the kinds REITs and homebuilders file (notes, secured,
#      credit lines, convertibles, loans) and checked against interest expense;
#      lending income is impure; a REIT that mostly holds loans is a lender;
#      more receivables tags; implausible share counts are doubtful; a CIK
#      deny-list for activities a SIC code hides; share counts rescaled for
#      splits after they were filed.
# v12: bars, tobacco stores and three cruise lines are excluded; in a mixed-activity sector
#      (restaurants, grocers, convenience, variety and warehouse stores, drug
#      stores, grocery wholesale, food manufacturing) a pass needs a Shariah
#      index's inclusion, else it is doubtful.
# v13: the index veto counts a renamed company held under its old ticker, on that
#      ticker's days; partial rescreens pass the day's other rows as peers.
# v14: the index veto counts a reused ticker for its current holder only from the
#      day it took it; a placeholder CUSIP ("N/A") recovers no ticker.
# v15: interest and revenue of a fiscal year that ended inside this calendar year
#      are read once its report is due; until then they were a year behind.
# v16: weapons makers are excluded, by name, and in the industries that mix them with
#      civil work a pass needs a Shariah index's inclusion (so do fuel stations and the
#      restaurants filed under 5810); a pass no halal fund holds needs somebody to have
#      read what the company does; SPUS judges the S&P 500's companies whatever their
#      size and no others, a company the halal world funds hold is not a US one, and a
#      company HLAL left out stays doubtful when it shrinks below its range; the funds'
#      own daily lists before their filings; no price for ten days is no price; a
#      depositary or preferred share is not read as common stock; a statement's share
#      count in millions gives way to the cover page's.
# v17: bonds and deposits due after a year count as interest-bearing securities;
#      interest income is read under eleven more names, and of the revenue's own year;
#      a report counts from the day it is filed, not from the day it is due;
#      borrowing no tag carries is added from the company's report; convertible notes
#      larger than the filed total are added to it; subordinated debt, warehouse lines,
#      finance leases filed in parts, and four more names of debt.
# v18: a foreign company is judged on the figures somebody read in its annual report
#      (compliance/foreign.py) and on nothing SEC's shared tags say, and is held back from
#      the bots when it passes; accounts in another currency are foreign whatever the form;
#      a fund holds a foreign company only under its whole name; a company somebody has
#      read is not doubted for its industry code.
METHOD = "aaoifi-sec-v18"
# A last close this much older than the market's: it no longer trades under that name.
MAX_PRICE_AGE = timedelta(days=10)
# Companies stop trading each on their own day: of 1,499 on 2026-12-18 ten had, no two on
# the same one. More than this many on one day is an update of our prices that failed, and
# doubting them all would empty the universe and sell what the bots hold.
MAX_STOPPED_TOGETHER = 10
# Every 10-K is due within 90 days of its year's end. The frames do not say when a
# figure was first filed, so a screen of a past day waits that long to see it.
ANNUAL_REPORT_DUE = timedelta(days=90)
BAD_PRICES = "price (closes below zero in its stored history)"
UNMAPPED = "not an SEC registrant (or ticker not mapped)"
_MIN_MONTHS = 12

_DEBT_TOTAL = "LongTermDebt"
_DEBT_PARTS = ("LongTermDebtNoncurrent", "LongTermDebtCurrent")
_DEBT_WITH_LEASES_TOTAL = "LongTermDebtAndCapitalLeaseObligationsIncludingCurrentMaturities"
_DEBT_WITH_LEASES = "LongTermDebtAndCapitalLeaseObligations"
_DEBT_WITH_LEASES_CURRENT = "LongTermDebtAndCapitalLeaseObligationsCurrent"
_DEBT_CURRENT = "DebtCurrent"
# Totals a filer may report instead of the families above.
_DEBT_AND_LEASES = "DebtAndCapitalLeaseObligations"
_DEBT_OTHER_TOTALS = (
    "DebtLongtermAndShorttermCombinedAmount",
    "DebtInstrumentCarryingAmount",
    "NotesAndLoansPayable",
)
# (kind, alternatives): an alternative is concepts summed (noncurrent + current);
# a kind is the largest alternative; the kinds are added together.
DEBT_KINDS: tuple[tuple[str, tuple[tuple[str, ...], ...]], ...] = (
    (
        "notes",
        (
            ("NotesPayable",),
            ("SeniorNotes",),
            ("SeniorLongTermNotes", "SeniorNotesCurrent"),
            ("LongTermNotesPayable", "NotesPayableCurrent"),
            ("UnsecuredDebt",),
            ("UnsecuredLongTermDebt", "UnsecuredDebtCurrent"),
        ),
    ),
    ("secured", (("SecuredDebt",), ("SecuredLongTermDebt", "SecuredDebtCurrent"))),
    ("credit lines", (("LineOfCredit",), ("LongTermLineOfCredit", "LinesOfCreditCurrent"))),
    (
        "convertibles",
        (
            ("ConvertibleDebt",),
            ("ConvertibleDebtNoncurrent", "ConvertibleDebtCurrent"),
            ("ConvertibleNotesPayable",),
            ("ConvertibleLongTermNotesPayable", "ConvertibleNotesPayableCurrent"),
        ),
    ),
    (
        "subordinated",
        (
            ("SubordinatedDebt",),
            ("SubordinatedLongTermDebt", "SubordinatedDebtCurrent"),
            ("JuniorSubordinatedDebentureOwedToUnconsolidatedSubsidiaryTrustNoncurrent",),
        ),
    ),
    (
        "loans",
        (
            ("LoansPayable",),
            ("OtherLongTermDebt",),
            ("OtherLongTermDebtNoncurrent", "OtherLongTermDebtCurrent"),
            ("OtherBorrowings",),
            ("OtherLoansPayable",),
        ),
    ),
)
_DEBT_KIND_CONCEPTS = tuple(
    dict.fromkeys(c for _, alternatives in DEBT_KINDS for alt in alternatives for c in alt)
)
_CASH_WIDE = "CashCashEquivalentsRestrictedCashAndRestrictedCashEquivalents"
_DILUTED_SHARES = "WeightedAverageNumberOfDilutedSharesOutstanding"
_LEASES = "FinanceLeaseLiability"
_LEASE_PARTS = ("FinanceLeaseLiabilityCurrent", "FinanceLeaseLiabilityNoncurrent")
_DEBT_EXTRA = (
    "ShortTermBorrowings",
    "CommercialPaper",
    "WarehouseAgreementBorrowings",  # JLL: lines that pay for loans it is about to sell
    _LEASES,
)
_CASH = "CashAndCashEquivalentsAtCarryingValue"
_CASH_PLAIN = "Cash"  # SLB tags its cash only as this
_BALANCE_SHARES = "CommonStockSharesOutstanding"  # balance-sheet count, one class only
_RECEIVABLES = (
    "AccountsReceivableNetCurrent",
    "ReceivablesNetCurrent",
    "AccountsNotesAndLoansReceivableNetCurrent",
)
_LOANS_HELD = (
    "MortgageLoansOnRealEstate",
    "LoansAndLeasesReceivableNetReportedAmount",
    "FinancingReceivableExcludingAccruedInterestAfterAllowanceForCreditLoss",
    "NotesReceivableNet",
)
_ASSETS = "Assets"
_SECURITIES = (
    "ShortTermInvestments",
    "MarketableSecuritiesCurrent",
    "AvailableForSaleSecuritiesDebtSecuritiesCurrent",
    "DebtSecuritiesHeldToMaturityAmortizedCostAfterAllowanceForCreditLossCurrent",
)
# What falls due after a year, and every bond a company holds whatever its term.
_SECURITIES_LONG = (
    "AvailableForSaleSecuritiesDebtSecuritiesNoncurrent",
    "MarketableSecuritiesNoncurrent",
    "DebtSecuritiesHeldToMaturityAmortizedCostAfterAllowanceForCreditLossNoncurrent",
)
_BONDS = "AvailableForSaleSecuritiesDebtSecurities"
_BONDS_NEAR = ("AvailableForSaleSecuritiesDebtSecuritiesCurrent", "MarketableSecuritiesCurrent")
_INVESTMENTS = "Investments"
_INTEREST = (
    "InvestmentIncomeInterest",
    "InterestIncomeOther",
    "InvestmentIncomeInterestAndDividend",
)
# The names interest income is filed under by those that use none of the above. Some
# hold a little else (a gain on a bond, "and other"), which errs high.
_INTEREST_WIDER = (
    "InvestmentIncomeNet",
    "InvestmentIncomeNonoperating",
    "InterestAndOtherIncome",
    "InterestIncomeDepositsWithFinancialInstitutions",
    "InterestIncomeInterestEarningAsset",
    "InterestIncomeDomesticDeposits",
    "InterestIncomeDebtSecuritiesOperating",
    "InterestIncomeDebtSecuritiesAvailableForSaleOperating",
)
# A lender's interest, and also the name some file the interest on their own cash under.
_INTEREST_OPERATING = "InterestIncomeOperating"
# Interest earned less interest paid.
_INTEREST_NET = ("InterestIncomeExpenseNonoperatingNet", "InterestIncomeExpenseNet")
_LENDER_INCOME = (
    "InterestAndDividendIncomeOperating",
    "InterestAndFeeIncomeLoansAndLeases",
    "InterestAndFeeIncomeLoansCommercial",
    "InterestAndFeeIncomeLoansConsumer",
    "InterestAndFeeIncomeLoansRealEstate",
    _INTEREST_OPERATING,
    "InterestIncomeSecuritiesMortgageBacked",
    "FinancialServicesRevenue",
)
_INTEREST_EXPENSE = (
    "InterestExpense",
    "InterestExpenseNonoperating",
    "InterestExpenseDebt",
    "InterestPaidNet",
)
# Currencies in which some company keeps US-GAAP accounts (on file in December 2026).
_CURRENCIES = ("CAD", "CNY", "EUR", "GBP", "HKD", "ILS", "INR", "JPY", "SGD")
_REVENUE = (
    "Revenues",
    "RevenueFromContractWithCustomerExcludingAssessedTax",
    "RevenueFromContractWithCustomerIncludingAssessedTax",
    "SalesRevenueNet",
)


def method_rank(method: str) -> int | None:
    """The version number of a method name ("aaoifi-sec-v11" -> 11), as the SQL
    function ``halal_screen_method_rank`` reads it; None when it has none."""
    match = re.search(r"-v([0-9]+)$", method)
    return int(match.group(1)) if match else None


SAME_YEAR = timedelta(days=20)  # two dates this near are one fiscal year's end
SHARE_CONFLICT = 3.0  # cover-page and diluted counts further apart than this: a units error
MOST_VALUABLE = 10e12  # no listed company is worth this much (the largest: about half)


def share_count(
    cover: float | None,
    diluted: float | None,
    *,
    price: float | None = None,
    balance: float | None = None,
) -> float | None:
    """The cover-page share count, unless the diluted count says it is mis-scaled.

    Filers sometimes tag shares at the wrong scale (Alcoa once reported 185
    trillion shares, Woodward 62 billion). A count that large shrinks every
    ratio towards zero, so when the two sources disagree by more than
    ``SHARE_CONFLICT`` the smaller wins: the larger ratios fail closed.

    Unless the smaller is the impossible one. McDonald's files its diluted
    average as 708.3 (millions): at that count its ``balance`` (the largest
    figure of its balance sheet the screen reads) would be more than
    ``IMPLAUSIBLE_RATIO`` times its market value, and the cover page's 706
    million gives a value a company can have.
    """
    if cover is None or diluted is None or diluted <= 0 or cover <= 0:
        return cover if cover is not None else diluted
    small, large = min(cover, diluted), max(cover, diluted)
    if large / small <= SHARE_CONFLICT:
        return cover
    if price and balance and balance > IMPLAUSIBLE_RATIO * small * price:
        if large * price < MOST_VALUABLE:
            return large
    return small


def _sum(*values: float | None) -> float | None:
    """Sum of the values present; None if none is."""
    present = [x for x in values if x is not None]
    return sum(present) if present else None


def _largest(*values: float | None) -> float | None:
    return max((x for x in values if x is not None), default=None)


def debt_of(v: Callable[[str], float | None]) -> tuple[float | None, dict[str, float | None]]:
    """Interest-bearing debt from one company's facts (``v``: concept -> value).

    Returns the debt (None when no debt concept is filed at all) and the two
    readings behind it, for the record. See the module docstring for why
    the larger reading wins and what each can overstate.
    """
    noncurrent = v(_DEBT_PARTS[0])
    read = {
        kind: _largest(*(_sum(*(v(c) for c in alt)) for alt in alternatives))
        for kind, alternatives in DEBT_KINDS
    }
    bare = _largest(
        v(_DEBT_TOTAL),
        _sum(noncurrent, v(_DEBT_PARTS[1])),
        _sum(noncurrent, v(_DEBT_CURRENT)) if noncurrent is not None else None,
        *(v(c) for c in _DEBT_OTHER_TOTALS),
    )
    leased = _largest(
        v(_DEBT_WITH_LEASES_TOTAL),
        _sum(v(_DEBT_WITH_LEASES), v(_DEBT_WITH_LEASES_CURRENT)),
        _sum(v(_DEBT_WITH_LEASES), v(_DEBT_CURRENT)) if noncurrent is None else None,
        v(_DEBT_AND_LEASES),
    )
    convertibles = read["convertibles"]
    if bare is not None and convertibles is not None and convertibles > bare:
        bare += convertibles  # they stand on a line of their own
    # Finance leases some file only as a current and a noncurrent part (Ovintiv): added
    # to what does not hold them, beyond the one figure for both that is an extra below.
    parts = max((_sum(*(v(c) for c in _LEASE_PARTS)) or 0.0) - (v(_LEASES) or 0.0), 0.0)
    totals = _largest(bare + parts if bare is not None else None, leased)
    kinds = _sum(*read.values())
    if kinds is not None:
        kinds += parts
    extras = _sum(*(v(e) for e in _DEBT_EXTRA))
    core = _largest(totals, kinds)
    debt = None if core is None and extras is None else (core or 0.0) + (extras or 0.0)
    return debt, {"debt_from_totals": totals, "debt_from_kinds": kinds, "debt_extras": extras}


def long_term(v: Callable[[str], float | None]) -> float | None:
    """Bonds and deposits due after a year (``v``: concept -> value); None when nothing
    is filed.

    Some file no such line but every bond they hold as one sum. What is due within a year
    comes off it where it has a line of its own. Where it has none, the bonds are either
    among the short-term investments (Bio-Rad) or beside them: larger than those, or
    adding up with them to a total it files, they are beside, and count whole (Argan's
    are Treasury notes, beside bank deposits). That errs high.

    ``LongTermInvestments`` is not read: it holds stakes in other companies too (Bio-Rad's
    $6B are Sartorius shares).
    """
    after = _largest(*(v(c) for c in _SECURITIES_LONG))
    every = v(_BONDS)
    if every is None:
        return after
    near = _largest(*(v(c) for c in _BONDS_NEAR))
    if near is None:
        short = v("ShortTermInvestments") or 0.0
        total = v(_INVESTMENTS) or 0.0
        beside = every > short or abs(total - short - every) <= 0.01 * total
        near = 0.0 if beside else every
    return _largest(after, max(every - near, 0.0))


@dataclass(frozen=True, slots=True)
class Held:
    """What one balance sheet holds in cash, deposits and bonds; None: it does not say."""

    cash: float | None
    near: float  # bonds and deposits due within a year
    after: float | None  # and later

    @property
    def soon(self) -> float | None:
        return None if self.cash is None else self.cash + self.near

    @property
    def all(self) -> float | None:
        return None if self.soon is None else self.soon + (self.after or 0.0)


def held_of(v: Callable[[str], float | None]) -> Held:
    cash = next((x for c in (_CASH, _CASH_WIDE, _CASH_PLAIN) if (x := v(c)) is not None), None)
    return Held(cash, _largest(*(v(s) for s in _SECURITIES)) or 0.0, long_term(v))


def _near(frames: list[dict[int, Fact]], cik: int, day: date) -> float | None:
    """``cik``'s value on the balance sheet of ``day``, or of a few days off."""
    facts = (frame.get(filer) for filer in lineage(cik) for frame in frames)
    return next((f.val for f in facts if f and abs(f.end - day) <= SAME_YEAR), None)


def _mean(values: Iterable[float | None]) -> float | None:
    present = [x for x in values if x is not None]
    return sum(present) / len(present) if present else None


def interest_of(
    exact: Sequence[Fact | None],
    wider: Sequence[Fact | None],
    net: Sequence[Fact | None],
    *,
    paid: float | None = None,
    expected: float = 0.0,
    year: date | None = None,
) -> tuple[float | None, float | None]:
    """(interest income, the least it can have been) of the fiscal year ending ``year``;
    one of the two at most, neither when nothing of that year is filed.

    A ``wider`` name may hold a part of it: ImmunityBio files what its bonds gain until
    they are repaid apart from the rest. So one that explains under a third of what the
    cash and bonds held in that year were ``expected`` to earn is only the least it can
    have been.

    ``net`` is what a company earned in interest less what it ``paid``: all it earned
    where it paid none (SiTime, Onto), else the least. Some file the interest they paid
    there, without its minus sign: a line no larger than the interest paid says nothing.
    """

    def of_year(facts: Sequence[Fact | None]) -> list[float]:
        return [f.val for f in facts if f and (year is None or abs(f.end - year) <= SAME_YEAR)]

    if named := of_year(exact):
        return named[0], None
    cost = max(paid or 0.0, 0.0)
    left = max(of_year(net), default=0.0)
    most = max(of_year(wider), default=0.0)
    if most <= 0 and cost == 0:
        most = left
    if most > 0:
        return (None, most) if most < expected / 3 else (most, None)
    return None, (left + cost if left > cost else None)


def _latest(facts: Sequence[Fact | None]) -> Fact | None:
    """The first of ``facts`` that has the newest fiscal year among them."""
    present = [f for f in facts if f is not None]
    newest = max((f.end for f in present), default=None)
    return next((f for f in present if newest and newest - f.end <= SAME_YEAR), None)


def _sales(facts: Sequence[Fact | None]) -> Fact | None:
    """``_latest`` of the revenue names, passing over a nought beside a real figure of the
    same year: Flowserve files "Revenues" of 0 next to billions of contract revenue."""
    newest = _latest(facts)
    if newest is None or newest.val != 0:
        return newest
    same = (f for f in facts if f is not None and abs(f.end - newest.end) <= SAME_YEAR)
    return next((f for f in same if f.val), newest)


def recent_quarter_instants(as_of: date, n: int = 5) -> list[str]:
    """SEC instant-frame periods for the last ``n`` completed quarters, newest first."""
    year, quarter = as_of.year, (as_of.month - 1) // 3  # quarters fully before as_of
    out = []
    for _ in range(n):
        if quarter == 0:
            year, quarter = year - 1, 4
        out.append(f"CY{year}Q{quarter}I")
        quarter -= 1
    return out


def _newest_fact(frames: list[dict[int, Fact]], cik: int) -> Fact | None:
    """The most recent fact across frames (ordered newest period first),
    from ``cik`` or, if it has none, its predecessor (compliance/successors.py)."""
    for filer in lineage(cik):
        best: Fact | None = None
        for frame in frames:
            fact = frame.get(filer)
            if fact is not None and (best is None or fact.end > best.end):
                best = fact
        if best is not None:
            return best
    return None


def _newest(frames: list[dict[int, Fact]], cik: int) -> float | None:
    fact = _newest_fact(frames, cik)
    return fact.val if fact is not None else None


def _on_file(sec: SecClient, fact: Fact, as_of: date, *, unknown: bool = False) -> bool:
    """Whether the filing that carries ``fact`` was in by ``as_of``. ``unknown``: the answer
    for a company whose submissions were not read, or a filing older than they go."""
    filed = sec.filed(fact.accn)
    return unknown if filed is None else filed <= as_of


async def _instant(
    sec: SecClient,
    concept: str,
    as_of: date,
    *,
    taxonomy: str = "us-gaap",
    unit: str = "USD",
    span: bool = False,
) -> list[dict[int, Fact]]:
    """A concept at each recent quarter's end, newest first (``span``: over the quarter),
    without what was filed after ``as_of``. The quarter still running holds the ends of
    some fiscal quarters (Micron's was 3 December): there a filing must be known to be in."""
    running = f"CY{as_of.year}Q{(as_of.month - 1) // 3 + 1}I"
    first, *closed = [
        await sec.frame(taxonomy, concept, unit, p.removesuffix("I") if span else p)
        for p in (running, *recent_quarter_instants(as_of))
    ]
    return [
        {cik: f for cik, f in first.items() if _on_file(sec, f, as_of)},
        *(
            {cik: f for cik, f in frame.items() if _on_file(sec, f, as_of, unknown=True)}
            for frame in closed
        ),
    ]


async def _annual(sec: SecClient, concept: str, as_of: date) -> list[dict[int, Fact]]:
    """The fiscal years a screen of ``as_of`` may read. Many end inside the calendar
    year (Micron's in early September): those count from the day their report is filed,
    or, where that day is no longer known, once it was due."""
    due = as_of - ANNUAL_REPORT_DUE
    this_year = await sec.frame("us-gaap", concept, "USD", f"CY{as_of.year}")
    return [
        {
            cik: fact
            for cik, fact in this_year.items()
            if fact.end <= due or _on_file(sec, fact, as_of)
        },
        await sec.frame("us-gaap", concept, "USD", f"CY{as_of.year - 1}"),
        await sec.frame("us-gaap", concept, "USD", f"CY{as_of.year - 2}"),
    ]


async def _other_currencies(sec: SecClient, as_of: date) -> dict[int, tuple[date, str]]:
    """CIK -> the newest balance sheet it keeps in another currency than dollars.

    Canadian companies may file 10-Ks (Imperial Oil, Canadian Pacific) and Chinese ones put
    a dollar column beside their yuan. We read dollars alone, so all we would have of these
    is what they happen to give in dollars.
    """
    out: dict[int, tuple[date, str]] = {}
    for unit in _CURRENCIES:
        for frame in await _instant(sec, _ASSETS, as_of, unit=unit):
            for cik, fact in frame.items():
                if cik not in out or fact.end > out[cik][0]:
                    out[cik] = (fact.end, unit)
    return out


async def _mapped_by_name(engine: AsyncEngine) -> dict[str, tuple[int, str]]:
    from halal_trader.compliance.delisted import mapped_ciks

    return await mapped_ciks(engine)


async def company_map(sec: SecClient, engine: AsyncEngine) -> dict[str, Company]:
    """Ticker -> SEC company as a screen reads it: SEC's current ticker file, then
    the tickers it no longer lists, matched to their filer by name
    (compliance/delisted.py). SEC's own current mapping wins."""
    companies = await sec.companies()
    for sym, (cik, title) in (await _mapped_by_name(engine)).items():
        companies.setdefault(sym, Company(cik, sym, title))
    return companies


def company_of(companies: Mapping[str, Company], symbol: str) -> Company | None:
    """``symbol``'s company in a ``company_map`` (SEC writes BRK.B as BRK-B)."""
    sym = symbol.upper()
    return companies.get(sym) or companies.get(sym.replace(".", "-"))


# Ratios a split or reverse split is declared in. A one-session jump in raw /
# adjusted close within SPLIT_TOLERANCE of one is a split; any other jump over
# ADJUSTMENT_JUMP is an adjustment we cannot read (a spin-off, a big special
# dividend). 5:4 and 4:3 are left out on purpose: rare as splits, and near
# the size of a spin-off, where reading one as the other would add shares.
_FORWARD = (1.5, 2.0, 2.5, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 10.0, 15.0, 20.0, 25.0, 30.0, 40.0, 50.0)
_REVERSE = (2, 3, 4, 5, 6, 8, 10, 12, 15, 20, 25, 30, 40, 50, 100)
SPLIT_RATIOS = (*_FORWARD, *(1.0 / x for x in _REVERSE))
# Every split in the stored bars of 2025-26 jumps within 0.03% of its ratio
# (APH 1.9998, KLAC 10.0000, ORLY 15.0006); Fortive's spin-off of Ralliant
# jumped 1.4933, 0.45% off 3:2, and must not read as a split (it would add
# half again to the share count). A split on an ex-dividend day misses too,
# and is left unknown (doubtful) until the next filing.
SPLIT_TOLERANCE = 0.003
ADJUSTMENT_JUMP = 1.2  # raw / adjusted moving more than this in a session is not a dividend
_STALE_JUMP = 1.4  # an adjusted close moving this much in a session, raw / adjusted not at all
# Raw / adjusted rising more than this in a session: shares were made fewer. A dividend moves
# it the other way, and rounding by 0.1%. Between June 2024 and December 2026 four companies'
# did in our bars, splits apart (UL, HON, TRI, DOW).
_CONSOLIDATED = 1.01


def split_ratio(jump: float) -> float | None:
    """The split ratio a one-session jump in raw / adjusted close is, or None."""
    for ratio in SPLIT_RATIOS:
        if abs(jump / ratio - 1.0) <= SPLIT_TOLERANCE:
            return ratio
    return None


@dataclass(frozen=True, slots=True)
class CorporateActions:
    """What the stored bars say happened to each symbol's share basis.

    ``splits``: symbol -> [(first session on the new basis, ratio or None)],
    a ratio of new shares per old (2.0 for 2:1, 0.1 for 1:10), None for an
    adjustment that is no split. ``stale``: symbol -> the session where the
    adjusted series jumps by a split ratio with the raw one (never
    re-adjusted after the split).

    The other two are read for foreign companies only (``_foreign``), whose share count
    comes once a year and whose US share may come to stand for more or fewer of theirs.
    ``consolidated``: symbol -> [(first session, new shares per old)], the consolidations
    too small to be told from a dividend by their size alone. ``jumps``: symbol -> every
    session its adjusted close moved by over ``_STALE_JUMP``, up or down.
    """

    splits: dict[str, list[tuple[date, float | None]]] = field(default_factory=dict)
    stale: dict[str, date] = field(default_factory=dict)
    consolidated: dict[str, list[tuple[date, float]]] = field(default_factory=dict)
    jumps: dict[str, list[date]] = field(default_factory=dict)


async def corporate_actions(
    engine: AsyncEngine, symbols: Sequence[str], since: date, through: date
) -> CorporateActions:
    """Splits and unreadable adjustments in (since, through], from raw vs adjusted bars."""
    async with engine.connect() as conn:
        rows = await conn.execute(
            text(
                """
                WITH s AS (
                    SELECT r.symbol, r.day, r.close AS raw, a.close AS adj,
                           lag(r.close) OVER w AS raw_prev, lag(a.close) OVER w AS adj_prev
                    FROM daily_bars r
                    JOIN daily_bars a
                      ON a.symbol = r.symbol AND a.day = r.day AND a.adjustment = 'all'
                    WHERE r.adjustment = 'raw' AND r.symbol = ANY(:s)
                      AND r.day >= :since AND r.day <= :through
                    WINDOW w AS (PARTITION BY r.symbol ORDER BY r.day)
                )
                SELECT symbol, day, raw, adj, raw_prev, adj_prev FROM s
                WHERE raw > 0 AND adj > 0 AND raw_prev > 0 AND adj_prev > 0
                  AND (abs(ln((raw_prev / adj_prev) / (raw / adj))) > ln(:jump)
                       OR ln((raw / adj) / (raw_prev / adj_prev)) > ln(:fewer)
                       OR abs(ln(adj_prev / adj)) > ln(:stale))
                ORDER BY symbol, day
                """
            ),
            {
                "s": [s.upper() for s in symbols],
                "since": since,
                "through": through,
                "jump": ADJUSTMENT_JUMP,
                "stale": _STALE_JUMP,
                "fewer": _CONSOLIDATED,
            },
        )
        found = CorporateActions()
        for r in rows:
            raw, adj, raw_prev, adj_prev = (
                float(r.raw),
                float(r.adj),
                float(r.raw_prev),
                float(r.adj_prev),
            )
            jump = (raw_prev / adj_prev) / (raw / adj)
            if max(adj_prev / adj, adj / adj_prev) > _STALE_JUMP:
                found.jumps.setdefault(r.symbol, []).append(r.day)
            if max(jump, 1.0 / jump) > ADJUSTMENT_JUMP:
                found.splits.setdefault(r.symbol, []).append((r.day, split_ratio(jump)))
                continue
            if 1.0 / jump > _CONSOLIDATED:
                found.consolidated.setdefault(r.symbol, []).append((r.day, jump))
            # Raw / adjusted held still while the adjusted close fell by a
            # forward-split ratio: the adjusted bars before this day were
            # fetched before a split and never re-adjusted (or the stock
            # really halved; either way the spot price is the safer basis).
            fell = adj_prev / adj
            if fell > 1.0 and split_ratio(fell) is not None:
                found.stale.setdefault(r.symbol, r.day)
    return found


def rescale(
    fact: Fact | None,
    actions: list[tuple[date, float | None]],
    *,
    known: date | None,
    through: date,
) -> tuple[float | None, str | None]:
    """A share count put on the basis of ``through``, or (None, why) if it cannot be.

    ``known``: the date from which the count reflects every split (the cover
    page's date, or the filing date of a financial statement); None when the
    filing date is unknown, and then only reverse splits apply.
    """
    if fact is None:
        return None, None
    factor = 1.0
    for day, ratio in actions:
        if day <= (known or fact.end) or day > through:
            continue
        if ratio is None:
            return None, (
                f"share count (an adjustment on {day} that is no split: "
                "spin-off or special dividend?)"
            )
        factor *= ratio if known is not None else min(ratio, 1.0)
    return fact.val * factor, None


class _Rebase:
    """One company's share counts, each put on the basis of the price day."""

    def __init__(
        self,
        sec: SecClient,
        cik: int,
        actions: list[tuple[date, float | None]],
        through: date,
    ) -> None:
        self.sec, self.cik, self.actions, self.through = sec, cik, actions, through
        self.issues: list[str] = []

    def count(self, frames: list[dict[int, Fact]], *, cover: bool = False) -> float | None:
        fact = _newest_fact(frames, self.cik)
        if fact is None or not self.actions:
            return fact.val if fact is not None else None
        known = fact.end if cover else self.sec.filed(fact.accn)
        value, issue = rescale(fact, self.actions, known=known, through=self.through)
        if issue is not None and issue not in self.issues:
            self.issues.append(issue)
        return value


Audit = dict[str, dict[str, float | None]]


class StalePrices(RuntimeError):
    """Our prices stopped, not the companies: a screen on them would say nothing."""


def _stopped(priced: Mapping[str, tuple[date, float]], newest: date) -> dict[str, tuple[str]]:
    """Symbol -> why its price cannot be used, for each that stopped trading: its last
    close is old beside the market's own (``newest``), however old that is."""
    last = {s: day for s, (day, _) in priced.items() if newest - day > MAX_PRICE_AGE}
    for day, n in Counter(last.values()).most_common(1):
        if n > MAX_STOPPED_TOGETHER:
            raise StalePrices(f"the prices of {n} companies all stop on {day}")
    return {s: (f"price (last traded on {day})",) for s, day in last.items()}


async def gather(
    sec: SecClient, engine: AsyncEngine, symbols: Sequence[str], as_of: date
) -> tuple[list[Fundamentals], dict[str, tuple[int | None, str]], dict[str, str], Audit]:
    """Fundamentals for each symbol, (cik, SIC description) for the record, company
    names, and the intermediate figures worth keeping beside each verdict."""
    companies = await company_map(sec, engine)
    # One frame first: where EDGAR is down this stops the run in half a minute, before
    # it is asked for every company's record.
    await sec.frame("us-gaap", _ASSETS, "USD", recent_quarter_instants(as_of)[0])
    records = await _records(sec, companies, symbols)
    frames = {
        c: await _instant(sec, c, as_of)
        for c in (
            _DEBT_TOTAL,
            *_DEBT_PARTS,
            _DEBT_WITH_LEASES_TOTAL,
            _DEBT_WITH_LEASES,
            _DEBT_WITH_LEASES_CURRENT,
            _DEBT_CURRENT,
            _DEBT_AND_LEASES,
            *_DEBT_OTHER_TOTALS,
            *_DEBT_KIND_CONCEPTS,
            *_DEBT_EXTRA,
            *_LEASE_PARTS,
            _CASH,
            _CASH_WIDE,
            _CASH_PLAIN,
            *_SECURITIES,
            *_SECURITIES_LONG,
            _BONDS,
            _INVESTMENTS,
            *_RECEIVABLES,
            *_LOANS_HELD,
            _ASSETS,
        )
    }
    shares = await _instant(
        sec, "EntityCommonStockSharesOutstanding", as_of, taxonomy="dei", unit="shares"
    )
    diluted = await _instant(sec, _DILUTED_SHARES, as_of, unit="shares", span=True)
    balance_shares = await _instant(sec, _BALANCE_SHARES, as_of, unit="shares")
    annual = {
        c: await _annual(sec, c, as_of)
        for c in (
            *_INTEREST,
            *_INTEREST_WIDER,
            *_INTEREST_NET,
            *_LENDER_INCOME,
            *_INTEREST_EXPENSE,
            *_REVENUE,
        )
    }
    elsewhere = await _other_currencies(sec, as_of)
    asked = [s.upper() for s in symbols]
    closes = await last_closes(engine, [*asked, *BENCHMARKS], on_or_before=as_of)
    priced = {sym: closes[sym] for sym in asked if sym in closes}
    prices = {sym: close for sym, (_, close) in priced.items()}
    unpriced = _stopped(priced, max((day for day, _ in closes.values()), default=as_of))
    async with engine.connect() as conn:
        rows = await conn.execute(
            text("SELECT symbol, name FROM market_assets WHERE symbol = ANY(:s)"),
            {"s": [s.upper() for s in symbols]},
        )
        kinds = {r.symbol: kind_of(r.name) for r in rows}
        rows = await conn.execute(
            text(
                """
                WITH month_end AS (
                    SELECT DISTINCT ON (symbol, date_trunc('month', day)) symbol, close
                    FROM daily_bars
                    WHERE adjustment = 'all' AND symbol = ANY(:s)
                      AND day <= :as_of AND day > :as_of - INTERVAL '36 months'
                    ORDER BY symbol, date_trunc('month', day), day DESC
                )
                SELECT symbol, avg(close) AS avg_close, min(close) AS lowest FROM month_end
                GROUP BY symbol HAVING count(*) >= :min_months
                """
            ),
            {"s": [s.upper() for s in symbols], "as_of": as_of, "min_months": _MIN_MONTHS},
        )
        averaged = {r.symbol: (float(r.avg_close), float(r.lowest)) for r in rows}
        adjusted_averages = {s: average for s, (average, _) in averaged.items()}
        for sym, (_, lowest) in averaged.items():
            if lowest <= 0:
                # International Paper's adjusted closes before its spin-off. The latest price
                # stands in, as for bars never re-adjusted: the company still counts in the
                # sizes a fund holds, and may fail, but it cannot pass on it.
                logger.warning(
                    "halal screen: %s has closes below zero: spot price used; re-fetch its "
                    "adjusted bars",
                    sym,
                )
                del adjusted_averages[sym]
                unpriced.setdefault(sym, (BAD_PRICES,))
        rows = await conn.execute(
            text(
                "SELECT symbol, close FROM daily_bars WHERE adjustment = 'all' AND (symbol, day) "
                "IN (SELECT unnest(CAST(:s AS TEXT[])), unnest(CAST(:d AS DATE[])))"
            ),
            {
                "s": [sym for sym in adjusted_averages if sym in priced],
                "d": [priced[sym][0] for sym in adjusted_averages if sym in priced],
            },
        )
        adjusted_now = {r.symbol: float(r.close) for r in rows}  # same session as the raw price
    # Adjusted closes carry every split and dividend up to the day the bars
    # were fetched, including those after ``as_of``, which the share count
    # filed at ``as_of`` knows nothing of. Raw / adjusted on ``as_of`` is
    # exactly that later adjustment; dividing it back out puts the average
    # on the share basis of ``as_of`` (without it, AMZN's 2019 average was
    # its price after the 2022 20:1 split, and its market cap 20x too small).
    averages = {
        sym: avg * prices[sym] / adjusted_now[sym]
        for sym, avg in adjusted_averages.items()
        if sym in prices and adjusted_now.get(sym)
    }
    # The window covers the 36-month average and every share fact read
    # (five quarters back, plus the cover page's lag).
    actions = await corporate_actions(engine, symbols, as_of - timedelta(days=3 * 366), as_of)
    for sym, day in actions.stale.items():
        if averages.pop(sym, None) is not None:
            logger.warning(
                "halal screen: %s adjusted bars jump with the raw ones on %s (fetched before "
                "a split?): spot price used; re-fetch its adjusted bars",
                sym,
                day,
            )

    out: list[Fundamentals] = []
    meta: dict[str, tuple[int | None, str]] = {}
    titles: dict[str, str] = {}
    audit: Audit = {}
    for symbol in symbols:
        sym = symbol.upper()
        company = company_of(companies, sym)
        kind = kinds.get(sym, "common")
        if company is None:
            out.append(
                Fundamentals(
                    sym,
                    None,
                    None,
                    prices.get(sym),
                    None,
                    None,
                    None,
                    None,
                    data_issues=unpriced.get(sym, ()),
                    kind=kind,
                )
            )
            meta[sym] = (None, UNMAPPED)
            continue
        cik = company.cik
        sic, sic_desc, foreign = records[sym]
        dollars = _newest_fact(frames[_ASSETS], cik)
        other = max((elsewhere[c] for c in lineage(cik) if c in elsewhere), default=None)
        foreign = (
            foreign
            or kind == "depositary"
            or cik in DEPOSITARY_10K
            or (other is not None and (dollars is None or dollars.end <= other[0]))
        )
        meta[sym] = (cik, sic_desc)
        titles[sym] = company.title

        def v(concept: str, cik: int = cik) -> float | None:
            return _newest(frames[concept], cik)

        def years(concepts: Sequence[str], cik: int = cik) -> list[Fact | None]:
            return [_newest_fact(annual[c], cik) for c in concepts]

        def yearly(concepts: Sequence[str]) -> list[float | None]:
            return [f.val if f is not None else None for f in years(concepts)]

        def on(day: date, cik: int = cik) -> Callable[[str], float | None]:
            return lambda concept: _near(frames[concept], cik, day)

        if foreign:
            read, audit[sym] = await _foreign(
                sec, cik, sym, as_of, actions, priced.get(sym, (as_of, 0.0))[0]
            )
            out.append(
                replace(
                    read,
                    sic=sic,
                    price=prices.get(sym),
                    average_price=averages.get(sym),
                    data_issues=(*unpriced.get(sym, ()), *read.data_issues),
                    kind=kind,
                )
            )
            continue

        holds = held_of(v)
        files_xbrl = holds.cash is not None or _newest(shares, cik) is not None
        debt, readings = debt_of(v)
        if debt is None and files_xbrl:
            debt = 0.0  # tags no debt at all; interest expense is the check (aaoifi)
        old: tuple[str, ...] = ()
        if (more := untagged(cik, as_of)) is not None:
            debt = (debt or 0.0) + more.usd
            if more.too_old(as_of):
                old = (f"borrowing its filings do not tag (last read for {more.end})",)
        sales = _sales(years(_REVENUE))
        in_year = (
            _mean(held_of(on(day)).all for day in (sales.end, sales.end - timedelta(days=365)))
            if sales is not None
            else None
        )
        paid = _largest(*yearly(_INTEREST_EXPENSE))
        interest, at_least = interest_of(
            years(_INTEREST),
            years(_INTEREST_WIDER),
            years(_INTEREST_NET),
            paid=paid,
            expected=ESTIMATED_YIELD * ((in_year if in_year is not None else holds.all) or 0.0),
            year=sales.end if sales is not None else None,
        )
        lent = dict(zip(_LENDER_INCOME, years(_LENDER_INCOME), strict=True))
        loans = _largest(*(v(c) for c in _LOANS_HELD))
        if (
            interest is None
            and not loans
            and {k for k, f in lent.items() if f} == {_INTEREST_OPERATING}
        ):
            # It lends nothing: this is what its own cash earned (Credo, Duolingo).
            own, least = interest_of(
                (),
                (lent.pop(_INTEREST_OPERATING),),
                (),
                expected=ESTIMATED_YIELD * ((in_year if in_year is not None else holds.all) or 0.0),
                year=sales.end if sales is not None else None,
            )
            interest, at_least = own, _largest(at_least, least)
        # Each share count on the basis of the price it multiplies (see the
        # module docstring): the cover page's from its own date, the
        # statements' from their filing date.
        on_basis = _Rebase(
            sec,
            cik,
            actions.splits.get(sym, []),
            priced[sym][0] if sym in priced else as_of,
        )
        receivables = _largest(*(v(c) for c in _RECEIVABLES))
        # The cover page's count, else the diluted average, else the balance
        # sheet's (HSY tags the cover page per share class, which frames
        # omit; the balance-sheet count is its common stock alone, so the
        # market cap errs small: ratios fail closed).
        share_total = share_count(
            on_basis.count(shares, cover=True),
            on_basis.count(diluted),
            price=averages.get(sym) or prices.get(sym),
            balance=_largest(debt, holds.all, receivables),
        ) or on_basis.count(balance_shares)
        issues = (*(on_basis.issues if share_total is None else ()), *unpriced.get(sym, ()), *old)
        cover_fact = _newest_fact(shares, cik)
        audit[sym] = {
            **readings,
            "debt_untagged": more.usd if more is not None else None,
            "long_term_securities": holds.after,
            "held_in_year": in_year,
            "interest_at_least": at_least,
            "interest_expense": paid,
            "lender_income": _largest(*(f.val for f in lent.values() if f)),
            "loans_receivable": loans,
            "total_assets": v(_ASSETS),
            "receivables": receivables,
            "shares_as_filed": cover_fact.val if cover_fact is not None else None,
        }
        out.append(
            Fundamentals(
                symbol=sym,
                sic=sic,
                shares_outstanding=share_total,
                price=prices.get(sym),
                interest_bearing_debt=debt,
                cash_and_securities=holds.soon,
                interest_income=interest,
                revenue=sales.val if sales is not None else None,
                average_price=averages.get(sym),
                receivables=receivables,
                cik=cik,
                interest_expense=audit[sym]["interest_expense"],
                lender_income=audit[sym]["lender_income"],
                loans_receivable=audit[sym]["loans_receivable"],
                total_assets=audit[sym]["total_assets"],
                data_issues=issues,
                kind=kind,
                long_term_securities=holds.after,
                held_in_year=in_year,
                interest_at_least=at_least,
                debt_with=more.what if more is not None else None,
            )
        )
    return out, meta, titles, audit


async def _foreign(
    sec: SecClient,
    cik: int,
    symbol: str,
    as_of: date,
    actions: CorporateActions,
    through: date,
) -> tuple[Fundamentals, dict[str, float | None]]:
    """A foreign company's figures in dollars, from its row (compliance/foreign.py), and what
    is worth keeping beside its verdict. Without a row it has none, whatever SEC serves."""
    a: Accounts | None
    try:
        reports = (
            [r for c in lineage(cik) for r in await sec.annual_reports(c)]
            if any(c in ACCOUNTS for c in lineage(cik))
            else []
        )
        a, why = accounts_at(cik, symbol, as_of, reports)
    except SecUnavailable:  # ``_records`` let this one company's record go, and counted it
        a, why = None, NO_RECORD
    nothing = Fundamentals(symbol, None, None, None, None, None, None, None, foreign_filer=True)
    if a is None:
        return replace(nothing, cik=cik, data_issues=(why,) if why else ()), {}

    def usd(amount: float | None) -> float | None:
        return None if amount is None else a.usd(amount)

    # The whole company in US shares: what one stands for changes like a split, and shows
    # as one in the US price (Embraer's went from four ordinary shares to one).
    shares = issue = None
    if a.shares is not None and a.per_us_share:
        count = Fact(a.shares * 1e6 / a.per_us_share, a.filed, "")
        changes = [*actions.splits.get(symbol, []), *actions.consolidated.get(symbol, [])]
        shares, issue = rescale(count, changes, known=a.filed, through=through)
        # Or it does not show: AstraZeneca's went from half an ordinary share to a whole one,
        # its price doubled, and the bars were never adjusted. A price that really jumped
        # looks the same, so somebody has to have looked.
        if unseen := [d for d in actions.jumps.get(symbol, []) if d not in a.jumps_seen]:
            shares, issue = None, jumped(max(unseen))
    interest, at_least = interest_income(a)
    return replace(
        nothing,
        shares_outstanding=shares,
        interest_bearing_debt=usd(a.debt),
        leases=usd(a.leases),
        cash_and_securities=usd(a.cash),
        interest_income=interest,
        interest_at_least=at_least,
        revenue=usd(a.revenue),
        receivables=usd(a.receivables),
        cik=cik,
        data_issues=(issue,) if issue else (),
        debt_with="its leases" if a.leases else None,
        cash_with=a.cash_with,
        accounts=a.source,
    ), {
        "leases": usd(a.leases),
        "interest_at_least": at_least,
        "receivables": usd(a.receivables),
        "shares_as_filed": None if a.shares is None else a.shares * 1e6,
        "ordinary_per_us_share": a.per_us_share,
        "currency_per_dollar": a.per_dollar,
    }


async def _records(
    sec: SecClient, companies: Mapping[str, Company], symbols: Sequence[str]
) -> dict[str, tuple[int | None, str, bool]]:
    """Symbol -> SIC code, its description, and whether it files as a foreigner, for each
    that SEC knows. Read before the figures: with these records come the days its reports
    were filed (``SecClient.filed``), which say what a screen of the day may read."""
    out: dict[str, tuple[int | None, str, bool]] = {}
    failed: list[str] = []
    mapped = {s: c for s in (x.upper() for x in symbols) if (c := company_of(companies, s))}
    for sym, company in mapped.items():
        try:
            sic, described = await sec.sic(company.cik)
            # A new registrant has no annual report yet: what its predecessor filed says it.
            foreign = [await sec.foreign_filer(cik) for cik in lineage(company.cik)]
            out[sym] = (sic, described, any(foreign))
        except SecUnavailable as exc:
            # One company's submissions record is not worth the night's
            # screen: without its industry code it is doubtful, never halal.
            logger.warning("halal screen: %s: %s", sym, exc)
            failed.append(sym)
            out[sym] = (None, SUBMISSIONS_UNAVAILABLE, False)
            if len(failed) > max(MAX_FAILED_NAMES, MAX_FAILED_SHARE * len(mapped)):
                # EDGAR is down, not one record missing: a screen with this many
                # doubtful names would empty the universe. Abort now (each record
                # takes half a minute to fail); the last screen stands.
                raise SecUnavailable(
                    f"submissions unavailable for {len(failed)} of the first {len(out)} "
                    f"companies ({', '.join(failed[:5])}, ...)"
                ) from exc
    return out


async def stored_peers(
    engine: AsyncEngine, companies: Mapping[str, Company], as_of: date, symbols: Collection[str]
) -> dict[str, Peer]:
    """The date's stored names other than ``symbols``, as ``run_screen``'s ``peers``.

    What a re-screen of ``symbols`` alone passes so the index veto sizes each
    range as the date's full run did: every other name on file for the date
    (``halal_screen_current``), with its stored market cap and SEC company name
    (``companies``, a ``company_map``).
    """
    from halal_trader.compliance.index_veto import Peer

    async with engine.connect() as conn:
        rows = (
            await conn.execute(
                text(
                    "SELECT symbol, metrics->>'market_cap' AS cap, "
                    "reasons::text LIKE '%foreign issuer%' AS foreign_issuer "
                    "FROM halal_screen_current "
                    "WHERE as_of = :d ORDER BY symbol"
                ),
                {"d": as_of},
            )
        ).all()
    return {
        r.symbol: Peer(
            0.0 if r.cap is None and r.foreign_issuer else to_float(r.cap),
            c.title if (c := company_of(companies, r.symbol)) else "",
        )
        for r in rows
        if r.symbol not in symbols
    }


@dataclass(frozen=True, slots=True)
class Screened:
    """One run's verdicts, and what each was read from."""

    as_of: date
    fundamentals: list[Fundamentals]
    results: list[ScreenResult]  # one for each of ``fundamentals``, in order
    meta: dict[str, tuple[int | None, str]]  # symbol -> CIK, SIC description
    audit: Audit


async def assess(
    sec: SecClient,
    engine: AsyncEngine,
    symbols: Sequence[str],
    as_of: date,
    *,
    peers: Mapping[str, Peer] | None = None,
    boards: Boards | None = None,
) -> Screened:
    """Screen ``symbols`` as of ``as_of``; nothing is stored (``run_screen`` does that).

    ``peers``: for a re-screen of a few names, the date's other screened
    names, so the index veto sizes its range as the full run did
    (``index_veto.apply_veto``). ``boards``: the lists the veto reads, when the
    caller has today's from the funds' houses; else what was filed by ``as_of``.
    """
    from halal_trader.compliance.boards import boards_at, last_exclusions
    from halal_trader.compliance.index_veto import SILENT, apply_veto, recall, require_board

    fundamentals, meta, titles, audit = await gather(sec, engine, symbols, as_of)
    boards = boards or await boards_at(sec, engine, as_of)
    foreigners = {f.symbol for f in fundamentals if f.foreign_filer}
    results = apply_veto(
        [screen(f) for f in fundamentals],
        titles,
        boards.funds,
        peers,
        parents=boards.parents,
        abroad=boards.abroad,
        foreign=foreigners,
        as_of=as_of,
    )
    unjudged = {
        r.symbol: cik
        for r in results
        if r.verdict == "halal"
        and set(r.funds.values()) <= {SILENT}
        and (cik := meta[r.symbol][0]) is not None
    }
    results = recall(results, await last_exclusions(engine, as_of, unjudged))
    results = require_board(
        results,
        {f.symbol: f.sic for f in fundamentals},
        titles,
        boards.funds,
        ciks={f.symbol: f.cik for f in fundamentals},
        foreign=foreigners,
        as_of=as_of,
    )
    results = hold_back(results, foreigners)
    return Screened(as_of, fundamentals, results, meta, audit)


async def run_screen(
    sec: SecClient,
    engine: AsyncEngine,
    symbols: Sequence[str],
    as_of: date,
    *,
    peers: Mapping[str, Peer] | None = None,
    boards: Boards | None = None,
) -> list[ScreenResult]:
    """``assess``, and store every verdict with its inputs."""
    run = await assess(sec, engine, symbols, as_of, peers=peers, boards=boards)
    async with engine.begin() as conn:
        for f, r in zip(run.fundamentals, run.results, strict=True):
            cik, sic_desc = run.meta.get(r.symbol, (None, ""))
            await conn.execute(
                text(
                    """
                    INSERT INTO halal_screen_results (as_of, symbol, cik, sic_description,
                        verdict, reasons, metrics, method, screened_at)
                    VALUES (:as_of, :symbol, :cik, :sic_desc, :verdict, CAST(:reasons AS JSONB),
                        CAST(:metrics AS JSONB), :method, now())
                    ON CONFLICT (as_of, symbol, method) DO UPDATE SET cik = EXCLUDED.cik,
                        sic_description = EXCLUDED.sic_description, verdict = EXCLUDED.verdict,
                        reasons = EXCLUDED.reasons, metrics = EXCLUDED.metrics,
                        screened_at = EXCLUDED.screened_at
                    """
                ),
                {
                    "as_of": as_of,
                    "symbol": r.symbol,
                    "cik": cik,
                    "sic_desc": sic_desc,
                    "verdict": r.verdict,
                    "reasons": json.dumps(r.reasons),
                    "metrics": json.dumps(
                        {
                            **r.metrics,
                            **run.audit.get(r.symbol, {}),
                            "interest_bearing_debt": f.interest_bearing_debt,
                            "cash_and_securities": f.cash_and_securities,
                            "interest_income": f.interest_income,
                            "revenue": f.revenue,
                            "shares_outstanding": f.shares_outstanding,
                            "price": f.price,
                            **r.said(),
                        }
                    ),
                    "method": METHOD,
                },
            )
    counts = {
        v: sum(1 for r in run.results if r.verdict == v) for v in ("halal", "not_halal", "doubtful")
    }
    logger.info("halal screen %s: %s", as_of, counts)
    return run.results
