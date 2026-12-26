"""Foreign companies: the accounts somebody has opened, and nothing else.

The screen reads US companies from the tags SEC shares. For a foreign one nothing is read
that way: most file under rules whose shared tags have not come out since 2020, a tag that
is missing hides debt instead of saying there is none (Taiwan Semiconductor's bonds are 96%
of what it owes), and one in five annual reports never reached SEC's facts service. So each
company here has the figures of its annual report as a person found them, one row a company,
and a foreign company without a row is doubtful, whatever else is known of it.

A row is written from the report's own pages:

* ``debt``: everything it borrowed at interest, with its bonds; ``leases`` apart, as foreign
  rules do not part a rented office from a machine bought in instalments. The screen judges
  it with them and without, and passes or fails it only when both say the same
  (``aaoifi.screen``);
* ``cash``: cash, deposits and every security that earns interest, whatever its term. A line
  that mixes bonds with shares counts whole, and ``cash_with`` says so;
* ``receivables``, ``revenue``, and ``interest``: the largest figure the report names for
  the interest it earned. Our estimate of 5% on its cash stays the least it can be;
* ``shares``: the ordinary shares that share in its profit, all classes, without those it
  holds itself; and ``per_us_share``: how many of them one US share stands for, **in the
  same report**. A later change shows in the US price as a split and is applied to both;
  a newer ratio beside this report's count would be applied twice.

Amounts are in millions of the report's currency as printed, shares in millions. A figure
the report does not give is None, never 0: a nought is a figure somebody saw. Each one's
page and words are in docs/halal_reads/, on the page of the day it was ``read``, one line
a figure, called as in ``FIGURES``: ``| TSM | debt | 1,032,988 | page F-5 | "..." |``
(tests/test_foreign.py looks each one up).

``per_dollar`` is how much of the currency one dollar bought at the period's end, from the
Federal Reserve's H.10 release; ``per_dollar_ecb`` the same from the European Central Bank,
which must agree within 1%. Mind the way round: H.10 prints euros and pounds as dollars for
one of them, so turn those over (``problems`` refuses a rate that looks upside down).

A row lapses ``GOOD_FOR`` after its period's end, when the company files another annual
report, or amends one after the row was read. Then it is doubtful until somebody opens the
new one.

**No bot buys these companies yet.** One that passes everything is stored as doubtful, with
``FOREIGN_HELD_BACK`` as its only reason and its grade beside the numbers; a person is told
that it passes and that the bots do not buy it (compliance/plain.py). Every order and every
list of halal stocks goes by the stored verdict, so ``FOREIGN_TRADED`` is the one switch.
The operator turns it on, not before 30 January 2027: the bots are being judged on the
stocks they have now.
"""

from __future__ import annotations

from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass, replace
from datetime import date, timedelta
from typing import Any, Final

from halal_trader.compliance.aaoifi import (
    ESTIMATED_YIELD,
    UNOPENED,
    Grade,
    ScreenResult,
    grade,
)
from halal_trader.compliance.successors import lineage

FOREIGN_TRADED = False  # the operator's to turn on, after 30 January 2027
FOREIGN_HELD_BACK: Final = "held back: a foreign company that passes; the bots do not buy these yet"

GOOD_FOR: Final = timedelta(days=456)  # fifteen months
FORMS: Final = ("20-F", "40-F", "10-K")

# Currency -> what one dollar has bought of it since 2022, with room on both sides. The
# range tells a rate from the same rate upside down, or from another currency's.
CURRENCIES: Final[Mapping[str, tuple[float, float]]] = {
    "AUD": (1.20, 1.80),
    "BRL": (4.0, 8.0),
    "CAD": (1.15, 1.60),
    "CHF": (0.70, 1.02),
    "CNY": (6.0, 8.0),
    "DKK": (5.5, 8.0),
    "EUR": (0.75, 1.06),
    "GBP": (0.65, 0.95),
    "HKD": (7.7, 7.9),
    "INR": (74.0, 105.0),
    "JPY": (110.0, 175.0),
    "KRW": (1_150.0, 1_650.0),
    "MXN": (15.0, 23.0),
    "NOK": (8.0, 12.5),
    "SEK": (8.0, 12.0),
    "TWD": (27.0, 35.0),
    "USD": (1.0, 1.0),
    "ZAR": (13.0, 21.0),
}
NOT_AT_ECB: Final = frozenset({"TWD"})  # the central bank gives no rate for it


@dataclass(frozen=True, slots=True, kw_only=True)
class Accounts:
    """One annual report of one company, as somebody read it. None: it does not say."""

    symbol: str  # the US line the ratio is of
    end: date  # the balance sheet's day
    form: str
    filed: date
    read: date  # the day it was opened: its page in docs/halal_reads/
    link: str  # to the report on sec.gov
    currency: str
    per_dollar: float
    per_dollar_ecb: float | None = None
    # millions of ``currency``
    debt: float | None
    leases: float | None
    cash: float | None
    receivables: float | None
    revenue: float | None
    interest: float | None
    # millions
    shares: float | None
    per_us_share: float | None
    # finishes "Cash and bonds: 31.0% of its market value, with ..."
    cash_with: str | None = None

    def usd(self, amount: float) -> float:
        return amount * 1e6 / self.per_dollar

    @property
    def source(self) -> str:
        return f"{self.form} to {self.end}, in {self.currency}"


# What a row must give, and how a reason names it.
FIGURES: Final[Mapping[str, str]] = {
    "debt": "debt",
    "leases": "leases",
    "cash": "cash",
    "receivables": "receivables",
    "revenue": "revenue",
    "interest": "interest income",
    "shares": "shares",
    "per_us_share": "shares to one US share",
}

# CIK -> its row, by name. Written from docs/halal_reads/; ``problems`` checks each.
ACCOUNTS: Final[dict[int, Accounts]] = {}


def problems(cik: int, a: Accounts) -> list[str]:
    """What cannot be right in a row; a row with any is not used."""
    out = []
    if a.form not in FORMS:
        out.append(f"form {a.form}")
    if not any(
        a.link.startswith(f"https://www.sec.gov/Archives/edgar/data/{c}/") for c in lineage(cik)
    ):
        out.append("its link is not to a filing of this company")
    if not a.end < a.filed <= a.read:
        out.append("the period's end, the filing and the reading are not in that order")
    elif a.filed - a.end > timedelta(days=270):
        out.append("filed over nine months after the period's end")
    if a.currency not in CURRENCIES:
        out.append(f"currency {a.currency}")
    else:
        low, high = CURRENCIES[a.currency]
        if not low <= a.per_dollar <= high:
            out.append(f"{a.per_dollar:g} {a.currency} to the dollar (upside down?)")
        elif a.currency != "USD" and a.per_dollar_ecb is None:
            if a.currency not in NOT_AT_ECB:
                out.append("no second rate")
        elif a.per_dollar_ecb is not None:
            if abs(a.per_dollar_ecb / a.per_dollar - 1) > 0.01:
                out.append("the two rates are over 1% apart")
    given = {name: v for name in FIGURES if (v := getattr(a, name)) is not None}
    if below := [name for name, v in given.items() if v < 0]:
        out.append(f"below zero: {', '.join(below)}")
    if none := [n for n in ("revenue", "shares", "per_us_share") if given.get(n) == 0]:
        out.append(f"nought: {', '.join(none)}")
    if a.per_us_share is not None and not 0.01 <= a.per_us_share <= 100:
        out.append(f"{a.per_us_share:g} shares to one US share")
    # Written in thousands or in units: no listed company has two trillion dollars of any
    # of these, nor 200 billion shares.
    money = ("debt", "leases", "cash", "receivables", "revenue", "interest")
    if a.currency in CURRENCIES and a.per_dollar > 0:
        if large := [n for n in money if n in given and a.usd(given[n]) > 2e12]:
            out.append(f"too large to be in millions: {', '.join(large)}")
    if (a.shares or 0.0) > 200_000:
        out.append("too many shares to be in millions")
    return out


def accounts_at(
    cik: int, symbol: str, as_of: date, reports: Sequence[tuple[str, date]]
) -> tuple[Accounts | None, str | None]:
    """The row a screen of ``as_of`` may read for ``cik``, or None and why there is none.

    ``reports``: the (form, day filed) of the company's annual reports and their amendments,
    from SEC's record of it (``SecClient.annual_reports``). The row's own must be there: a
    report we cannot find, we cannot tell from one that has been replaced.
    """

    def no(why: str) -> tuple[None, str]:
        return None, f"accounts (foreign issuer: {why})"

    a = next((ACCOUNTS[c] for c in lineage(cik) if c in ACCOUNTS), None)
    if a is None or a.filed > as_of or a.symbol != symbol:
        return None, UNOPENED
    if wrong := problems(cik, a):
        return no(f"its row does not hold together, {'; '.join(wrong)}".translate(_BRACKETS))
    if as_of - a.end > GOOD_FOR:
        return no(f"those read are to {a.end}, over 15 months old")
    if (a.form, a.filed) not in reports:
        return no(f"its {a.form} of {a.filed} is not in the record of its filings")
    newer = [
        filed
        for form, filed in reports
        if (a.read if form.endswith("/A") else a.filed) < filed <= as_of
    ]
    if newer:
        return no(f"those read are to {a.end}, and it filed newer ones on {max(newer)}")
    if blank := [name for key, name in FIGURES.items() if getattr(a, key) is None]:
        return no(f"its report gives no figure for {', '.join(blank)}")
    return a, None


_BRACKETS: Final = str.maketrans("()", "[]")  # a reason's own brackets close it


def interest_income(a: Accounts) -> tuple[float | None, float | None]:
    """(what it earned in interest, the least it can have been), one of the two, in dollars:
    the figure its report names, or, where that is under our estimate on its cash, only the
    least. Birkenstock names 0.1 million of the 5.2 it received."""
    if a.interest is None or a.cash is None:
        return None, None
    named = a.usd(a.interest)
    return (named, None) if named >= ESTIMATED_YIELD * a.usd(a.cash) else (None, named)


# ── a pass the bots may not use yet ───────────────────────────────────


def hold_back(results: Sequence[ScreenResult], foreign: Collection[str]) -> list[ScreenResult]:
    """Every pass of a ``foreign`` company made doubtful, its grade kept, while
    ``FOREIGN_TRADED`` is off. The last word of a screen: nothing may pass one after it."""
    if FOREIGN_TRADED:
        return list(results)
    return [
        replace(
            r,
            verdict="doubtful",
            reasons=[*r.reasons, FOREIGN_HELD_BACK],
            held_back=graded.letter if (graded := grade("halal", r.metrics)) else "",
        )
        if r.verdict == "halal" and r.symbol in foreign
        else r
        for r in results
    ]


def held_back(verdict: str, reasons: Sequence[str]) -> bool:
    """Whether a stored verdict is a pass that only waits for ``FOREIGN_TRADED``."""
    return verdict == "doubtful" and list(reasons) == [FOREIGN_HELD_BACK]


def grade_shown(
    verdict: str, reasons: Sequence[str], metrics: Mapping[str, Any] | None
) -> Grade | None:
    """The grade a person is shown. For a held-back company it is what its numbers earn,
    where ``aaoifi.grade``, which the lists of halal stocks read, gives none."""
    return grade("halal" if held_back(verdict, reasons) else verdict, metrics)
