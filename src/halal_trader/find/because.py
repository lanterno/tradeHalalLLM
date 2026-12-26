"""Why a company became halal, or stopped being so, between two screens: our rule
changed, or the company did.

``word`` compares two stored verdicts and answers

* ``rule``: our rule changed, not the company;
* ``company``: its own numbers moved, not our rule;
* ``either``: our rule changed too, so it may not be the company;
* None: not known, and nothing is said.

Two screens made by different methods prove nothing by themselves: Halliburton became
halal between v17 and v18 because its market value rose. So a ratio that crossed its
limit is worked out again as if only the market value had moved; where that gives the
ratio stored, the rule had no part in it.

A company may fail for several reasons at once, and each is asked about. One it brought
about alone is enough to stop passing; to pass again every one of them had to go.
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Final, Literal

from halal_trader.compliance.aaoifi import BUSINESS, RATIO_NAMES
from halal_trader.compliance.foreign import held_back
from halal_trader.compliance.index_veto import UNVERIFIED

Word = Literal["rule", "company", "either"]

SAME: Final = 0.01  # a ratio this close (relative) to the expected one did not move by itself
OF_SALES: Final = "impure_income_ratio"  # over revenue; the others are over the market value
FILINGS: Final = ("10-k", "10-q", "20-f", "40-f")  # the kinds of ``events`` that bring new numbers
_OVER: Final = re.compile(r" [\d.,]+% >= (\d+)%$")


@dataclass(frozen=True, slots=True)
class Stored:
    """One row of ``halal_screen_current``, as far as this needs it."""

    verdict: str
    reasons: Sequence[str]
    method: str
    metrics: Mapping[str, Any]


def crossed(older: Stored, newer: Stored) -> bool:
    """Halal on one side and not on the other, and something can be said of it. A foreign
    company that passes and is only held back is not halal in the stored verdict: that is
    neither its numbers nor a rule about them."""
    if (older.verdict == "halal") == (newer.verdict == "halal"):
        return False
    return not any(held_back(x.verdict, x.reasons) for x in (older, newer))


def _over(reason: str) -> tuple[str, float] | None:
    """The ratio a reason says is over its limit, and that limit."""
    for key, name in RATIO_NAMES.items():
        if reason.startswith(name) and (m := _OVER.fullmatch(reason.removeprefix(name))):
            return key, int(m[1]) / 100
    return None


def _new_report(older: Stored, newer: Stored) -> bool:
    """Whether the newer screen counts the shares, or what is owed to the company, from
    another report. A report reaches a screen days after it is filed (Micron's of 17
    December 2026 on the 23rd), so its date alone does not tell."""
    shares = [x.metrics.get("shares_outstanding") for x in (older, newer)]
    if None not in shares and shares[0] != shares[1]:
        return True
    was, now = (
        (x.metrics.get("receivables_ratio") or 0.0) * (x.metrics.get("market_cap") or 0.0)
        for x in (older, newer)
    )
    return bool(abs(now - was) > SAME * max(was, now))


def word(older: Stored, newer: Stored, *, filed: bool) -> Word | None:
    """``filed``: it filed a report between the two screens, or we cannot tell."""
    if not crossed(older, newer):
        return None
    failing, passing = (newer, older) if older.verdict == "halal" else (older, newer)
    changed = older.method != newer.method
    filed = filed or _new_report(older, newer)
    said = {
        _of_reason(str(r), older, newer, passing, changed=changed, filed=filed)
        for r in failing.reasons or ("",)
    }
    if len(said) == 1:
        return said.pop()
    if failing is newer and "company" in said:
        return "company"
    return "either" if changed else None


def _of_reason(
    reason: str, older: Stored, newer: Stored, passing: Stored, *, changed: bool, filed: bool
) -> Word | None:
    """:func:`word`, of one of the reasons it fails for."""
    if (over := _over(reason)) is not None:
        key, limit = over
        was, now = older.metrics.get(key), newer.metrics.get(key)
        cap_was, cap_now = older.metrics.get("market_cap"), newer.metrics.get("market_cap")
        if was is None or now is None or not cap_was or not cap_now:
            return "either" if changed else None
        if not changed:
            return "company"
        if passing.metrics[key] >= limit:  # it passed over this limit: the limit is what moved
            return "rule"
        expected = was if key == OF_SALES else was * cap_was / cap_now
        if abs(now - expected) <= SAME * expected:
            return "company"
        return "either" if filed else "rule"
    if not changed:
        return None
    if reason.startswith((BUSINESS, UNVERIFIED)) and not filed:
        return "rule"
    return "either"
