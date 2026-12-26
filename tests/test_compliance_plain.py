"""Every reason the screen can give, in words a person can read."""

from __future__ import annotations

import re
from dataclasses import replace
from datetime import date

import pytest

from halal_trader.compliance.aaoifi import (
    MIXED_ACTIVITY_SIC,
    PROHIBITED_SIC,
    Fundamentals,
    ScreenResult,
    screen,
)
from halal_trader.compliance.businesses_read import SINCE
from halal_trader.compliance.exclusions import DENIED, NEEDS_A_BOARD, denied
from halal_trader.compliance.index_veto import (
    Exclusion,
    IndexView,
    apply_veto,
    recall,
    require_board,
)
from halal_trader.compliance.plain import _NAMED, Plain, read

# Words that belong in the record and not in front of a person.
JARGON = re.compile(
    r"\bSIC\b|\d{4}\)|riba|gharar|REIT|AAOIFI|Shariah|\bindex\b|N-PORT|impermissible|not computable"
    r"|mis-scaled|ADR|FromContract|excluded by|\bNone\b|\bnan\b"
)


def _f(**kw: object) -> Fundamentals:
    base: dict[str, object] = dict(
        symbol="CO",
        sic=3571,
        shares_outstanding=1_000.0,
        price=100.0,
        interest_bearing_debt=10_000.0,
        cash_and_securities=20_000.0,
        interest_income=100.0,
        revenue=50_000.0,
    )
    base.update(kw)
    return Fundamentals(**base)  # type: ignore[arg-type]


def _said(r: ScreenResult, name: str | None = None) -> Plain:
    said = read(r.verdict, r.reasons, {**r.metrics, **r.said()}, name)
    assert said.why.endswith(".") and not said.why.endswith("..")
    assert said.why[0].isupper() and "  " not in said.why
    assert len(said.why) <= 260, said.why  # five lines on a phone
    assert not JARGON.search(said.why), said.why
    assert (said.state == "passes") is (r.verdict == "halal")
    return said


def test_every_business_reason_reads_plainly_and_fails() -> None:
    for low, high, reason in PROHIBITED_SIC:
        for sic in {low, high}:
            r = screen(_f(sic=sic))
            assert reason in r.reasons[0]
            assert _said(r).state == "fails"
            assert "not one we accept" not in _said(r).why, reason  # each has words of its own
    for cik in DENIED:
        said = _said(screen(_f(cik=cik, sic=7372)))
        assert said.state == "fails" and "not one we accept" not in said.why, denied(cik)


@pytest.mark.parametrize(
    ("sic", "words"),
    [
        (7990, "leisure"),  # Disney files here beside DraftKings: not "gambling" for both
        (7011, "hotels"),
        (6798, "lends"),
        (2080, "alcohol"),
    ],
)
def test_a_business_is_called_what_it_is(sic: int, words: str) -> None:
    r = screen(_f(sic=sic, loans_receivable=60.0, total_assets=100.0))
    assert words in _said(r).why


def test_a_named_companys_own_report_is_quoted_as_it_stands() -> None:
    kratos = _said(screen(_f(cik=1069258, sic=3760)))
    assert kratos.why == (
        "It makes weapons, or parts for them: military drones, engines for missiles, rocket "
        "motors, and electronics for radar and missile systems."
    )
    (woodward,) = require_board([screen(_f(cik=108312, sic=3620))], {}, {}, [], ciks={"CO": 108312})
    assert _said(woodward) == Plain(
        "fails",  # doubtful on the record: only a halal fund's word could let it pass
        "Part of its work is for weapons: defence is 19.6% of sales, with parts for guided bombs, "
        "missiles, fighter jets and attack helicopters. No halal fund holds it.",
    )
    (pinterest,) = require_board(
        [screen(_f(cik=1506293, sic=7370))], {}, {}, [], ciks={"CO": 1506293}
    )
    assert _said(pinterest).why.startswith("It lives from adverts: nearly all its revenue")
    for cik, (_, reason) in NEEDS_A_BOARD.items():
        (r,) = require_board([screen(_f(cik=cik, sic=7372))], {}, {}, [], ciks={"CO": cik})
        assert reason.partition(": ")[2] in _said(r).why


def test_each_kind_of_reason_has_its_words_and_none_is_left_over() -> None:
    reasons = [reason for _, reason in (*DENIED.values(), *NEEDS_A_BOARD.values())]
    kinds = {r.partition(": ")[0] for r in reasons if r.partition(": ")[0] in _NAMED}
    assert kinds == set(_NAMED)
    assert all(r.partition(": ")[0] in _NAMED for _, r in NEEDS_A_BOARD.values())


def test_what_an_industry_may_hide_is_said_for_each_industry() -> None:
    for low, _, reason in MIXED_ACTIVITY_SIC:
        (r,) = require_board([screen(_f(sic=low))], {"CO": low}, {}, [])
        said = _said(r)
        assert said.state == "unknown" and "a business we do not accept" not in said.why, reason
        assert said.why.endswith("and no halal fund holds it.")


@pytest.mark.parametrize(
    ("kw", "why"),
    [
        (
            {"interest_bearing_debt": 41_000.0},
            "Debt: 41.0% of its market value. The limit is 30%.",
        ),
        (
            {"interest_bearing_debt": 62_000.0, "debt_with": "the loans on its stock of cars"},
            "Debt: 62.0% of its market value, with the loans on its stock of cars. "
            "The limit is 30%.",
        ),
        (
            {"cash_and_securities": 35_000.0},
            "Cash and bonds: 35.0% of its market value. The limit is 30%.",
        ),
        (
            {"receivables": 60_000.0},
            "Money owed to it: 60.0% of its market value. The limit is 49%.",
        ),
        (
            {"interest_income": 3_000.0},
            "Interest earned: 6.0% of its sales. The limit is 5%.",
        ),
        (
            {"interest_income": None, "revenue": 10_000.0},
            "Interest earned: 10.0% of its sales by our estimate. The limit is 5%.",
        ),
        (
            {"interest_income": 9_000.0, "revenue": 3_000.0},
            "It earns more from interest than from sales.",
        ),
        # Two over: the one furthest over its own limit.
        (
            {"interest_bearing_debt": 33_000.0, "interest_income": 5_000.0},
            "Interest earned: 10.0% of its sales. The limit is 5%.",
        ),
    ],
)
def test_a_number_over_its_limit_is_given_with_the_limit(kw: dict[str, object], why: str) -> None:
    assert _said(screen(_f(**kw))) == Plain("fails", why)


@pytest.mark.parametrize(
    ("kw", "words"),
    [
        ({"foreign_filer": True, "revenue": None}, "do not read its accounts yet"),
        ({"sic": None}, "could not match this company"),
        ({"revenue": None}, "could not read a number"),
        ({"shares_outstanding": 0.5}, "counts its shares in a way"),
        ({"interest_expense": 5_000.0}, "more interest than the debt"),
        (
            {"data_issues": ("borrowing its filings do not tag (last read for 2026-09-30)",)},
            "the sum we have is from 30 September 2026",
        ),
        (
            {"data_issues": ("price (last traded on 2026-10-30)",), "sic": None},
            "Nothing has traded under this ticker since 30 October 2026.",
        ),
        (
            {
                "shares_outstanding": None,
                "data_issues": (
                    "share count (an adjustment on 2026-10-03 that is no split: spin-off or "
                    "special dividend?)",
                ),
            },
            "on 3 October 2026",
        ),
        ({"kind": "preferred"}, "preferred shares"),
    ],
)
def test_what_is_missing_is_said(kw: dict[str, object], words: str) -> None:
    said = _said(screen(_f(**kw)))
    assert said.state == "unknown" and words in said.why


def test_a_foreign_company_on_an_older_screen_still_reads() -> None:
    adr = "not computable: market cap (foreign issuer: ADR ratio unknown)"
    assert "how many of its shares" in read("doubtful", [adr], {}).why
    more = read("doubtful", ["not computable: interest income / revenue", adr], {})
    assert more.why == "A foreign company. We do not read its accounts yet."


def test_a_fund_is_a_fund_whatever_the_screen_made_of_it() -> None:
    assert _said(screen(_f(kind="fund"))).state == "fund"
    # Screens before v16 did not know: the listed name does.
    old = ScreenResult("TQQQ", "doubtful", ["not computable: industry code"])
    assert _said(old, "ProShares UltraPro QQQ").state == "fund"
    coins = screen(_f(sic=6221))
    assert _said(coins, "iShares Bitcoin Trust ETF Shares").state == "fund"


# ── what the funds say ────────────────────────────────────────────────

DAY = date(2026, 12, 21)
CAPS = {f"H{i}": 10e9 + i * 1e9 for i in range(40)}


def _view(etf: str, *also: str) -> IndexView:
    return IndexView(etf, DAY, frozenset({*CAPS, *also}), frozenset(), DAY)


SP500 = IndexView("SPYM", DAY, frozenset({*CAPS, "CO"}), frozenset(), DAY)


def _judged(
    cap: float,
    *views: IndexView,
    abroad: bool = False,
    member: bool = True,
    result: ScreenResult | None = None,
) -> ScreenResult:
    """``CO``'s verdict after the funds' word; ``member``: of the S&P 500, whose list is known."""
    results = [ScreenResult(s, "halal", [], {"market_cap": c}) for s, c in CAPS.items()]
    results.append(result or ScreenResult("CO", "halal", [], {"market_cap": cap}))
    world = [IndexView("SPWO", DAY, frozenset({"CO"}), frozenset(), DAY)] if abroad else []
    parents = {"SPUS": SP500} if member else {}
    return apply_veto(results, {}, views, parents=parents, abroad=world, as_of=DAY)[-1]


@pytest.mark.parametrize(
    ("result", "state", "why"),
    [
        (
            _judged(30e9, _view("SPUS", "CO"), _view("HLAL", "CO")),
            "passes",
            "Its own numbers pass, and both halal funds hold it.",
        ),
        (
            _judged(5e9, _view("SPUS"), _view("HLAL", "CO"), member=False),
            "passes",
            "Its own numbers pass, and HLAL holds it.",
        ),
        (
            _judged(30e9, _view("SPUS"), _view("HLAL"), abroad=True, member=False),
            "passes",
            "Its own numbers pass, and a halal world fund holds it.",
        ),
        (
            _judged(5e9, _view("SPUS"), _view("HLAL"), member=False),
            "passes",
            "Its own numbers pass. No halal fund holds it, and probably none could, so this rests "
            "on our own count.",
        ),
        (
            _judged(30e9, _view("SPUS"), _view("HLAL", "CO")),
            "unsettled",
            "Its own numbers pass. HLAL holds it; SPUS leaves it out.",
        ),
        (
            _judged(30e9, _view("SPUS"), _view("HLAL")),
            "left_out",
            "Its own numbers pass, but neither halal fund holds it.",
        ),
        (
            _judged(30e9, _view("HLAL")),
            "left_out",
            "Its own numbers pass, but HLAL leaves it out.",
        ),
        # Without the S&P 500's list, SPUS's absence is a guess and is told as one.
        (
            _judged(30e9, _view("SPUS"), member=False),
            "left_out",
            "Its own numbers pass, but SPUS does not hold it, and by its size it probably could.",
        ),
        (
            _judged(30e9, _view("HLAL", "CO"), _view("SPUS"), member=False),
            "unsettled",
            "Its own numbers pass. HLAL holds it; SPUS does not, and by its size it probably "
            "could.",
        ),
    ],
)
def test_what_the_funds_say(result: ScreenResult, state: str, why: str) -> None:
    assert _said(result) == Plain(state, why)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    ("views", "words"),
    [
        ([_view("HLAL", "CO")], " HLAL still holds it."),
        ([_view("HLAL", "CO"), _view("SPUS", "CO")], " Both halal funds still hold it."),
        # Told only who holds it, a person hears half of what the funds say.
        ([_view("HLAL"), _view("SPUS", "CO")], " SPUS still holds it; HLAL leaves it out."),
        ([_view("HLAL")], " HLAL leaves it out."),
        ([_view("HLAL"), _view("SPUS")], " Both halal funds leave it out."),
    ],
)
def test_a_failing_number_says_what_both_funds_say(views: list[IndexView], words: str) -> None:
    failed = screen(_f(interest_bearing_debt=41_000.0))
    failed.metrics["market_cap"] = 30e9
    said = _said(_judged(30e9, *views, result=failed))
    assert said.why == f"Debt: 41.0% of its market value. The limit is 30%.{words}"


def test_a_missing_number_says_who_leaves_it_out() -> None:
    unread = screen(_f(revenue=None))
    unread.metrics["market_cap"] = 30e9
    assert _said(_judged(30e9, _view("HLAL"), result=unread)).why.endswith(
        "a number we need from its filings. HLAL leaves it out."
    )


def _axon(result: ScreenResult) -> ScreenResult:
    return require_board([result], {"CO": 3812}, {}, [], ciks={"CO": 1069183}, as_of=DAY)[0]


def test_what_its_own_report_names_is_said_whatever_it_failed_on() -> None:
    taser = " Part of its work is for weapons: electric stun weapons for police"
    left_out = _axon(_judged(30e9, _view("SPUS"), _view("HLAL", "CO")))
    assert left_out.reasons[0].startswith("excluded by") and len(left_out.reasons) == 1
    assert _said(left_out).why.startswith(
        f"Its own numbers pass. HLAL holds it; SPUS leaves it out.{taser}"
    )
    over = _axon(screen(_f(interest_bearing_debt=41_000.0)))
    assert _said(over).why.startswith(f"Debt: 41.0% of its market value. The limit is 30%.{taser}")
    # A fund's word lets it pass, and the person still hears what the fund looked past.
    held = _axon(_judged(30e9, _view("SPUS", "CO"), _view("HLAL", "CO")))
    assert _said(held).state == "passes"
    assert _said(held).why.startswith(f"Its own numbers pass, and both halal funds hold it.{taser}")


def test_what_an_industry_often_hides_is_said_only_when_no_fund_that_looked_holds_it() -> None:
    def shop(result: ScreenResult) -> str:
        return _said(require_board([result], {"CO": 5411}, {}, [], as_of=DAY)[0]).why

    neither = shop(_judged(30e9, _view("SPUS"), _view("HLAL")))
    assert neither == (
        "Its own numbers pass, but neither halal fund holds it. It may sell alcohol or tobacco."
    )
    one = shop(_judged(30e9, _view("SPUS"), _view("HLAL", "CO")))
    assert one == "Its own numbers pass. HLAL holds it; SPUS leaves it out."


def test_a_company_nobody_has_read_waits() -> None:
    (r,) = require_board([screen(_f(cik=1))], {"CO": 3571}, {}, [], ciks={"CO": 1}, as_of=SINCE)
    assert _said(r) == Plain(
        "unknown",
        "Its own numbers pass, but no halal fund holds it and we have not read what it does yet.",
    )


def test_a_fund_that_holds_the_common_stock_does_not_hold_the_preferred() -> None:
    preferred = screen(_f(kind="preferred"))
    (r,) = apply_veto([preferred], {}, [_view("HLAL", "CO")])
    assert _said(r).why == "These are preferred shares. We screen a company's common stock only."


def test_a_named_business_is_the_answer_whatever_number_is_missing() -> None:
    # Visa's revenue is not under a tag we read. "We could not read a number" hid what it does.
    visa = ScreenResult("V", "doubtful", ["not computable: interest income / revenue"])
    visa = replace(
        visa, activity="payments: it runs the Visa card network", funds={"SPUS": "leaves out"}
    )
    assert _said(visa) == Plain(
        "fails", "It lives from payment fees: it runs the Visa card network. SPUS leaves it out."
    )
    # Where a fund does hold it, the number is what is missing.
    held = _said(replace(visa, funds={"SPUS": "holds"}))
    assert held.state == "unknown" and held.why.startswith("We could not read a number we need")
    assert "SPUS holds it. It lives from payment fees" in held.why


def test_a_forbidden_business_a_fund_holds_is_told_with_the_fund() -> None:
    omnicom = replace(screen(_f(sic=7311)), funds={"HLAL": "holds", "SPUS": "leaves out"})
    assert _said(omnicom).why == (
        "It is in media or advertising. HLAL still holds it; SPUS leaves it out."
    )


def test_a_number_just_over_its_limit_does_not_read_as_the_limit() -> None:
    halliburton = screen(_f(interest_bearing_debt=30_027.0))
    assert _said(halliburton).why == "Debt: 30.03% of its market value. The limit is 30%."


def test_an_old_refusal_is_dated() -> None:
    no = {"CO": Exclusion("HLAL", date(2024, 6, 30))}
    (r,) = recall([_judged(5e9, _view("HLAL"), member=False)], no)
    told = (
        "Its own numbers pass. HLAL left it out in June 2024 and no halal fund has held it since. "
        "It is probably outside what that fund can hold now."
    )
    assert _said(r) == Plain("unsettled", told)
    axon = _said(_axon(r))
    assert axon.state == "fails" and axon.why.startswith("Part of its work is for weapons: ")
    assert axon.why.endswith(" HLAL left it out in June 2024 and no halal fund has held it since.")


def test_a_verdict_stored_before_the_funds_were_noted_still_reads() -> None:
    veto = ["excluded by HLAL's Shariah index (holdings filed 2026-10-21) although within its size"]
    assert read("not_halal", veto, {}).why == "Its own numbers pass, but HLAL leaves it out."
    assert read("halal", [], {}) == Plain("passes", "Its own numbers pass.")
    assert read("not_halal", ["something new"], None).state == "fails"
