"""What kind of security a listing is, read from the name it trades under.

The screen divides a company's balance sheet by its market value: shares times
price. That is only right for the company's common stock.

* **fund**: an ETF, an ETN or a closed-end fund. There is no company to screen.
* **depositary**: American Depositary Shares, each standing for some number of
  the ordinary shares the filings count (13 for BeOne, whose market value read
  13 times too large while it filed 10-Ks like a US company).
* **preferred**: a claim that ranks before the common stock. Alphabet's
  depositary preferred shares were screened as if 12 billion of them traded.
"""

from __future__ import annotations

import re
from typing import Final, Literal

Kind = Literal["common", "fund", "depositary", "preferred"]

# Companies whose US shares are depositary shares although they file 10-Ks like a US company.
# Known by their number, so that a change of the listed name cannot make common stock of them.
DEPOSITARY_10K: Final[dict[int, str]] = {1651308: "BeOne Medicines Ltd."}

COMPANY: Final[frozenset[Kind]] = frozenset({"common", "depositary"})  # a share in a company

_KINDS: Final[tuple[tuple[Kind, re.Pattern[str]], ...]] = (
    ("fund", re.compile(r"\b(?:ETFs?|ETNs?|Fund|ProShares)\b|Exchange[- ]Traded", re.I)),
    ("preferred", re.compile(r"\bPreferred\b", re.I)),
    ("depositary", re.compile(r"American Deposit[ao]ry (?:Share|Receipt)|\bAD[SR]s?\b", re.I)),
)


def kind_of(name: str | None) -> Kind:
    """``name``: the security's name on Alpaca's list; "common" when it has none."""
    return next((kind for kind, pattern in _KINDS if pattern.search(name or "")), "common")
