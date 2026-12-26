"""The screen's verdict on one company in words a person can read.

A verdict's ``reasons`` are written for the record: they name the SIC code, the
filing and the threshold. A person who looks up a stock on a phone wants to know
where it stands and what is wrong with it. ``read`` turns the one into the other,
from what is stored with every verdict, so a screen of any method reads the same
way: a sentence or two (``why``), and one of six states:

* **passes**: the screen holds it halal, or it is a foreign company that passes and only
  the bots are held back from (compliance/foreign.py): the sentence then says so;
* **unsettled**: its own numbers pass and the halal funds do not agree: one holds
  it and another leaves it out, or the one that left it out cannot judge it now;
* **left_out**: its own numbers pass, and no halal fund that could hold it does;
* **fails**: its business, or one of its numbers over a limit. A business that only a
  halal fund's word could let pass (``exclusions.NEEDS_A_BOARD``) and none gives it
  is one of these, though its verdict is ``doubtful``: there is nothing left to wait for;
* **unknown**: something needed to tell is missing;
* **fund**: not a company at all.

Only the first is halal, and the bots go by the stored verdict, never by this. The strict
option (2026-10-02) makes no difference between the others; a person deciding for himself
may. So both sides are told: the fund that leaves a company out beside the one that holds
it, and what its own report names (``ScreenResult.activity``) whatever it failed on.

It says nothing the reasons do not: a phrase here is chosen by the reason's own
words. A reason it does not know falls back to what can always be said (that the
business is not accepted, that a number is missing), and
``tests/test_compliance_plain.py`` walks every reason the screen can give.
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import date
from typing import Any, Final, Literal

from halal_trader.compliance.aaoifi import (
    BUSINESS,
    DEBT_LIMIT,
    GRADED,
    LEASES_DECIDE,
    NEAR,
    TOO_NEAR,
)
from halal_trader.compliance.foreign import held_back
from halal_trader.compliance.index_veto import (
    HOLDS,
    LEAVES_OUT,
    PARENT_NAMES,
    RECALLED,
    UNREAD,
    UNVERIFIED,
)
from halal_trader.compliance.securities import kind_of

State = Literal["passes", "unsettled", "left_out", "fails", "unknown", "fund"]


@dataclass(frozen=True, slots=True)
class Plain:
    state: State
    why: str


_US_FUNDS: Final = ("SPUS", "HLAL")

# A company named in ``exclusions`` has a reason of the form "kind: what its own report
# says", which is shown as it stands behind these words.
_NAMED: Final[dict[str, str]] = {
    "weapons": "It makes weapons, or parts for them",
    "partly weapons": "Part of its work is for weapons",
    "armies": "It lives from work for armies",
    "partly armies": "Part of its work is for armies",
    "partly defence": "Part of its work is for defence",
    "partly guns": "It also sells guns",
    "adverts": "It lives from adverts",
    "partly adverts": "Part of what it earns is from adverts",
    "media": "It lives from film, music, games or television",
    "partly media": "Part of what it earns is from media",
    "partly games": "It also sells video games",
    "gambling": "It earns from gambling",
    "cruises": "It runs cruise ships",
    "hotel bookings": "It lives from booking hotel stays",
    "partly pork": "It also sells pork",
    "partly pork producers": "Part of its work is for pork producers",
    "partly fuel stations": "It also runs fuel stations",
    "tobacco": "It sells tobacco",
    "interest": "It earns too much interest",
    "lending": "It lends at interest",
    "partly lending": "It also earns from lending",
    "partly finance": "Part of what it earns is from finance",
    "partly insurance": "It also sells insurance",
    "partly protection plans": "It also sells protection plans, which work like insurance",
    "insurers": "It works for insurers",
    "partly insurers": "Part of its work is for insurers",
    "insurers and banks": "It works for insurers and banks",
    "banks": "It works for banks and lenders",
    "partly banks": "Part of its work is for banks and lenders",
    "debt ratings": "It lives from rating debt",
    "partly debt ratings": "Part of its work is rating debt",
    "payments": "It lives from payment fees",
    "partly payments": "Part of what it earns is payment fees",
}
_FILER: Final = re.compile(r" \([^()]*, excluded by name\)$")  # exclusions.denied adds it
# What a prohibited business is, by the words its reason uses; the first that fits.
_ACTIVITIES: Final[tuple[tuple[str, str], ...]] = (
    ("weapons", "It makes weapons, or parts for them."),
    ("cruise", "It runs cruise ships, with bars and casinos."),
    ("hotels? ", "It runs hotels, with alcohol, or casinos."),
    ("mortgage REIT|loans to shoppers|lends", "It lends at interest."),
    ("custodial", "Much of what it earns is interest."),
    ("insurance", "It is in insurance."),
    ("amusement", "It is in leisure, entertainment or gambling."),
    ("casino|betting|gaming", "It earns from gambling."),
    ("motion picture|video rental|recorded music|movie", "It is in film, music or entertainment."),
    ("advertis|broadcasting|media", "It is in media or advertising."),
    ("tobacco", "It sells tobacco."),
    ("beer|wine|liquor|alcohol|drinking|beverages", "It sells alcohol."),
    ("pork", "It packs meat, with pork."),
    ("bank", "It is filed as a finance company: banking, lending or dealing in securities."),
    ("financial", "It is filed as a finance company: it holds or trades investments."),
)
# What a company may earn that its filings do not show, by the words of its activity.
_HIDDEN: Final[tuple[tuple[str, str], ...]] = (
    ("weapons|military", "Part of its work may be for weapons"),
    ("alcohol, pork", "It may sell alcohol or pork"),
    ("alcohol, tobacco", "It may sell alcohol or tobacco"),
    ("alcohol", "It may sell alcohol"),
    ("pork", "It may sell pork"),
    ("gambling", "It may earn from gambling"),
    ("advertising|media|entertainment", "It may earn from advertising or entertainment"),
    ("lend|interest|insurance|bank", "It may earn from lending or insurance"),
)
_RATIOS: Final = {
    "debt_ratio": "Debt",
    "cash_ratio": "Cash and bonds",
    "receivables_ratio": "Money owed to it",
    "impure_income_ratio": "Interest earned",
}


def _named(said: str) -> str | None:
    """A named company's reason as a sentence, or None when it is not one."""
    kind, _, rest = said.partition(": ")
    if kind not in _NAMED or not rest:
        return None
    return f"{_NAMED[kind]}: {_FILER.sub('', rest)}."


def _first(patterns: Sequence[tuple[str, str]], said: str) -> str | None:
    return next((words for pattern, words in patterns if re.search(pattern, said)), None)


def _day(iso: str) -> str:
    d = date.fromisoformat(iso)
    return f"{d.day} {d:%B %Y}"


def _said_by_funds(funds: Mapping[str, str], still: str = "") -> str:
    """What the halal funds say of it, as a sentence to follow another; "" when none speaks."""
    held = [f for f in _US_FUNDS if funds.get(f) == HOLDS]
    out = [f for f in _US_FUNDS if funds.get(f) == LEAVES_OUT]
    if len(held) == len(_US_FUNDS):
        return f" Both halal funds {still}hold it."
    if held and out:
        return f" {held[0]} {still}holds it; {out[0]} leaves it out."
    if held:
        return f" {held[0]} {still}holds it."
    if HOLDS in funds.values():
        return f" A halal world fund {still}holds it."
    if len(out) == len(_US_FUNDS):
        return " Both halal funds leave it out."
    return f" {out[0]} leaves it out." if out else ""


def _beside(activity: str | None, funds: Mapping[str, str]) -> str:
    """What its business may earn, as a sentence to follow another: what its own report
    names, always; what its industry often hides, only when no fund that looked holds it."""
    if activity is None:
        return ""
    if (named := _named(activity)) is not None:
        return f" {named}"
    if HOLDS in funds.values() or (words := _first(_HIDDEN, activity)) is None:
        return ""
    return f" {words}."


def _refused(reasons: Sequence[str]) -> tuple[str, str] | None:
    """The fund that left it out when it still could hold it, and the month (``recall``)."""
    said = " ".join(reasons)
    if m := re.search(re.escape(RECALLED) + r"(\w+)'s Shariah index left it out on (\S+),", said):
        return m[1], f"{date.fromisoformat(m[2]):%B %Y}"
    return None


def _passes(funds: Mapping[str, str]) -> str:
    held = [f for f in _US_FUNDS if funds.get(f) == HOLDS]
    if len(held) == len(_US_FUNDS):
        return "Its own numbers pass, and both halal funds hold it."
    if held:
        return f"Its own numbers pass, and {held[0]} holds it."
    if HOLDS in funds.values():
        return "Its own numbers pass, and a halal world fund holds it."
    if funds:
        return (
            "Its own numbers pass. No halal fund holds it, and probably none could, "
            "so this rests on our own count."
        )
    return "Its own numbers pass."


def _left_out(reasons: Sequence[str], funds: Mapping[str, str]) -> Plain:
    by = {m[1]: r for r in reasons if (m := re.match(r"excluded by (\w+)'s Shariah index", r))}
    # Judged by its size, for want of the list of what the fund could hold: a guess.
    guess = [f for f, r in by.items() if f in PARENT_NAMES and "within its size range" in r]
    out = [f for f in _US_FUNDS if funds.get(f) == LEAVES_OUT or (f in by and f not in guess)]
    held = [f for f in _US_FUNDS if funds.get(f) == HOLDS]
    if not out:
        no = "and by its size it probably could."
        if held:
            told = f"Its own numbers pass. {held[0]} holds it; {guess[0]} does not, {no}"
            return Plain("unsettled", told)
        return Plain("left_out", f"Its own numbers pass, but {guess[0]} does not hold it, {no}")
    if held:
        return Plain(
            "unsettled", f"Its own numbers pass. {held[0]} holds it; {out[0]} leaves it out."
        )
    if len(out) == len(_US_FUNDS):
        return Plain("left_out", "Its own numbers pass, but neither halal fund holds it.")
    return Plain("left_out", f"Its own numbers pass, but {out[0]} leaves it out.")


def _with(key: str, metrics: Mapping[str, Any]) -> str:
    """What a figure includes that a person would not expect in it."""
    beside = metrics.get({"debt_ratio": "debt_with", "cash_ratio": "cash_with"}.get(key, ""))
    return f", with {beside}" if beside else ""


def _undecided(reasons: Sequence[str], metrics: Mapping[str, Any]) -> str | None:
    """A foreign company whose numbers are all there and do not settle it."""
    if any(r.startswith(LEASES_DECIDE) for r in reasons):
        without, both = metrics.get("debt_ratio_without_leases"), metrics.get("debt_ratio")
        much = f": {without:.1%} without them, {both:.1%} with them" if without and both else ""
        return (
            "A foreign company. Whether its debt passes depends on how its leases are counted"
            f"{much}. The limit is {DEBT_LIMIT:.0%}."
        )
    if any(r.startswith(TOO_NEAR) for r in reasons):
        use, key, limit = max(
            (float(metrics.get(key) or 0.0) / limit, key, limit) for key, limit in GRADED
        )
        of = "its sales" if key == "impure_income_ratio" else "its market value"
        return (
            f"{_RATIOS[key]}: {use * limit:.1%} of {of}{_with(key, metrics)}. The limit is "
            f"{limit:.0%}, and we pass a foreign company only under {NEAR * limit:.1%}: its "
            "accounts reach us once a year."
        )
    return None


def _over(metrics: Mapping[str, Any], funds: Mapping[str, str]) -> str | None:
    """The ratio furthest over its limit."""
    over = [
        (float(value) / limit, key, float(value), limit)
        for key, limit in GRADED
        if (value := metrics.get(key)) is not None and float(value) >= limit
    ]
    if not over:
        return None
    _, key, value, limit = max(over)
    funds_say = _said_by_funds(funds, "still ")
    guess = " by our estimate" if metrics.get("impure_income_estimated") else ""
    if key == "impure_income_ratio" and value >= 1:
        return f"It earns more from interest than from sales{guess}.{funds_say}"
    much = f"{value:.1%}"
    if much == f"{limit:.1%}":  # just over: at one decimal it would read as the limit itself
        much = f"{value:.2%}"
    of = f"its sales{guess}" if key == "impure_income_ratio" else "its market value"
    of += _with(key, metrics)
    return f"{_RATIOS[key]}: {much} of {of}. The limit is {limit:.0%}.{funds_say}"


def _unknown(
    reasons: Sequence[str],
    funds: Mapping[str, str],
    activity: str | None,
    metrics: Mapping[str, Any],
) -> Plain:
    """Why a verdict is doubtful."""
    said = " ".join(reasons)
    if "a fund, not a company" in said:
        return _FUND
    if "a preferred share" in said:  # what the funds hold is the company's common stock
        return Plain(
            "unknown", "These are preferred shares. We screen a company's common stock only."
        )
    if "last traded on" in said:
        return Plain("unknown", _missing(said, alone=True))
    unverified = next((r for r in reasons if r.startswith(UNVERIFIED)), None)
    hidden = unverified and unverified.removeprefix(UNVERIFIED).split("; impermissible")[0]
    refused = _refused(reasons)
    since = refused and f"{refused[0]} left it out in {refused[1]} and no halal fund has held it"
    named = _named(activity or hidden or "")
    if named is not None and HOLDS not in funds.values():
        # What its own report names is the answer, whatever number is missing beside it.
        word = f" {since} since." if since else _said_by_funds(funds) or " No halal fund holds it."
        return Plain("fails", named + word)
    if since:
        outside = "It is probably outside what that fund can hold now."
        return Plain(
            "unsettled",
            f"Its own numbers pass. {since} since. {outside}{_beside(activity, funds)}",
        )
    if hidden == UNREAD:
        return Plain(
            "unknown",
            "Its own numbers pass, but no halal fund holds it and we have not read what it "
            "does yet.",
        )
    if hidden:
        words = _first(_HIDDEN, hidden) or "It may earn from a business we do not accept"
        return Plain("unknown", f"{words}, and no halal fund holds it.")
    missing = _undecided(reasons, metrics) or _missing(said, alone=len(reasons) == 1)
    return Plain("unknown", missing + _said_by_funds(funds) + _beside(activity, funds))


def _missing(said: str, *, alone: bool) -> str:
    """What the screen could not read, of the reasons ``said``; ``alone``: only that."""
    if m := re.search(r"last traded on (\S+)\)", said):
        return (
            f"Nothing has traded under this ticker since {_day(m[1])}. The company was probably "
            "bought or renamed."
        )
    if "closes below zero" in said:
        return "The prices we stored for it are damaged, so we cannot tell yet."
    if "foreign issuer" in said:
        if m := re.search(r"those read are to ([\d-]+), over", said):
            return f"A foreign company. The accounts we read are to {_day(m[1])}, too old to go by."
        if "it filed newer ones" in said:
            return "A foreign company. It has filed newer accounts than the ones we read."
        if "gives no figure for" in said:
            return "A foreign company. Its report does not give every number we need."
        if m := re.search(r"its US price jumped on ([\d-]+),", said):
            return (
                f"A foreign company. Its price jumped on {_day(m[1])}, and we have not checked "
                "whether one US share still stands for as many of its shares."
            )
        if re.search("does not hold together|not in the record|did not give the record", said):
            return (
                "A foreign company. We have read its accounts, but could not check them when we "
                "last screened it."
            )
        if alone and "ADR ratio" in said:  # a screen before v18
            return (
                "A foreign company. We have its accounts, but not how many of its shares "
                "one US share stands for."
            )
        return "A foreign company. We do not read its accounts yet."
    if "industry code" in said:
        return "We could not match this company to its filings, so we cannot tell yet."
    if "mis-scaled" in said:
        return "Its filing counts its shares in a way we read wrongly, so we cannot tell yet."
    if m := re.search(r"share count \(an adjustment on (\S+) ", said):
        return (
            f"It split off or paid out a large part of itself on {_day(m[1])}, and its share "
            "count does not match yet."
        )
    if m := re.search(r"filings do not tag \(last read for (\S+)\)", said):
        return (
            "Part of its debt stands only in the text of its reports, and the sum we have "
            f"is from {_day(m[1])}."
        )
    if "interest expense implies" in said:
        return "It pays more interest than the debt we can see explains."
    return "We could not read a number we need from its filings."


_FUND: Final = Plain("fund", "A fund, not a company. We do not screen what funds hold.")


def read(
    verdict: str,
    reasons: Sequence[str],
    metrics: Mapping[str, Any] | None,
    name: str | None = None,
) -> Plain:
    """A stored verdict (``halal_screen_current``) in plain words; ``name``: the security's."""
    metrics = metrics or {}
    funds: Mapping[str, str] = metrics.get("funds") or {}
    activity: str | None = metrics.get("activity")
    if verdict == "halal":
        # A fund's word is what lets a company pass whose own report names something.
        return Plain("passes", _passes(funds) + _beside(activity, funds))
    if kind_of(name) == "fund":
        return _FUND
    if held_back(verdict, reasons):
        passes = _passes(funds) + _beside(activity, funds)
        return Plain("passes", f"{passes} Our bots do not buy it yet.")
    if verdict == "doubtful":
        return _unknown(reasons, funds, activity, metrics)
    if (business := next((r for r in reasons if r.startswith(BUSINESS)), None)) is not None:
        said = business.removeprefix(BUSINESS)
        words = _named(said) or _first(_ACTIVITIES, said) or "Its business is not one we accept."
        held = _said_by_funds(funds, "still ") if HOLDS in funds.values() else ""
        return Plain("fails", words + held)
    if (over := _over(metrics, funds)) is not None:
        return Plain("fails", over + _beside(activity, funds))
    if any(r.startswith("excluded by") for r in reasons):
        told = _left_out(reasons, funds)
        return Plain(told.state, told.why + _beside(activity, funds))
    return Plain("fails", "It does not pass our screen.")
