"""Borrowing a company's report shows and none of its standard tags carries.

The screen reads debt from the tags every filer shares (``runner.debt_of``). Some
borrowing has no such tag, so a company can owe it and read as nearly free of debt:

* a car dealer's **floor plan** loans, which pay for the cars on its lots until they
  sell, at interest. Penske's come to more than its other debt;
* **royalties sold for cash** by a medicine maker: the buyer is repaid out of future
  sales, and the accounts carry the sum as a liability with an interest charge;
* notes a company files under a tag of its own making (Coeur).

Where that borrowing is 5% of the company's market value or more, it stands here as its
balance sheets give it, and is added to the debt the tags carry. A bank that pays a
company's suppliers early is not borrowing of this kind (Fluence). The sums were read
with the reports of docs/halal_reads/2026-12-23.md, for the companies that pass with no
halal fund's word; for one a fund holds, that fund has looked.

Each company has the sum of its last annual report and that of its newest balance sheet,
so a screen of a past day reads what stood on file then; before the first of them it reads
none. The newest is good for ``GOOD_FOR``. After that it is too old to add and too large
to leave out: the company is doubtful until somebody reads its new balance sheet and
writes the sum here.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, timedelta
from typing import Final

from halal_trader.compliance.successors import lineage

GOOD_FOR: Final = timedelta(days=456)  # five quarters: by then a new annual report is out


@dataclass(frozen=True, slots=True)
class Borrowing:
    usd: float
    end: date  # the balance sheet that shows it
    filed: date  # known from here on
    what: str  # finishes "Debt: 62.0% of its market value, with ..."

    def too_old(self, as_of: date) -> bool:
        return as_of - self.end > GOOD_FOR


_ROYALTIES: Final = "the royalties it sold for cash"
_CARS: Final = "the loans on its stock of cars"
_YEAR: Final = date(2025, 12, 31)
_SEPTEMBER: Final = date(2026, 9, 30)

# CIK -> what its balance sheets show, oldest first; by name.
UNTAGGED: Final[dict[int, tuple[Borrowing, ...]]] = {
    # Arrowhead Pharmaceuticals (ARWR)
    879407: (
        Borrowing(367.4e6, date(2025, 9, 30), date(2025, 11, 25), _ROYALTIES),
        Borrowing(400.4e6, _SEPTEMBER, date(2026, 11, 12), _ROYALTIES),
    ),
    # BridgeBio Pharma (BBIO): 855.0 and 11.2 million, then 884.1 and 36.1
    1743881: (
        Borrowing(866.3e6, _YEAR, date(2026, 2, 24), _ROYALTIES),
        Borrowing(920.1e6, _SEPTEMBER, date(2026, 10, 29), _ROYALTIES),
    ),
    # Coeur Mining (CDE): the notes of note 8, net of their costs
    215466: (
        Borrowing(290.8e6, _YEAR, date(2026, 2, 18), "its notes"),
        Borrowing(701.2e6, _SEPTEMBER, date(2026, 11, 4), "its notes"),
    ),
    # ImmunityBio (IBRX): at the value the balance sheet gives it, 480 million to repay
    1326110: (
        Borrowing(477.1e6, _YEAR, date(2026, 2, 23), "a loan from its founder's company"),
        Borrowing(834.9e6, _SEPTEMBER, date(2026, 11, 9), "a loan from its founder's company"),
    ),
    # Liquidia (LQDA): 58.4 and 132.9 million owed to HealthCare Royalty, then 45.8 and 116.4
    1819576: (
        Borrowing(191.3e6, _YEAR, date(2026, 3, 5), "a loan it repays out of its sales"),
        Borrowing(162.1e6, _SEPTEMBER, date(2026, 11, 10), "a loan it repays out of its sales"),
    ),
    # Penske Automotive (PAG): owed to car makers' lenders, and to others (non-trade)
    1019849: (
        Borrowing(4_094.3e6, _YEAR, date(2026, 2, 27), _CARS),  # 2,532.8 and 1,561.5
        Borrowing(4_262.0e6, _SEPTEMBER, date(2026, 10, 29), _CARS),  # 2,602.2 and 1,659.8
    ),
    # Reliance (RS): netted against the policies on the balance sheet, given in note 9
    861884: (
        Borrowing(
            1_000.0e6,
            _YEAR,
            date(2026, 2, 26),
            "what it borrowed against its life insurance policies",
        ),
    ),
    # Ultragenyx (RARE): 69 and 1,147 million, then 80 and 1,106
    1515673: (
        Borrowing(1_216.0e6, _YEAR, date(2026, 2, 18), _ROYALTIES),
        Borrowing(1_186.0e6, _SEPTEMBER, date(2026, 11, 4), _ROYALTIES),
    ),
}


def untagged(cik: int, as_of: date) -> Borrowing | None:
    """What ``cik`` owes that no tag carries, as a screen of ``as_of`` could know it."""
    sums = next((UNTAGGED[c] for c in lineage(cik) if c in UNTAGGED), ())
    return next((b for b in reversed(sums) if b.filed <= as_of), None)
