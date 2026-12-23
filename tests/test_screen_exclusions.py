"""Activities a SIC code hides: the CIK deny-list, and SIC 2080's allow-list."""

from __future__ import annotations

from pathlib import Path

import pytest

from halal_trader.compliance.aaoifi import (
    Fundamentals,
    mixed_activity,
    prohibited_activity,
    screen,
)
from halal_trader.compliance.businesses_read import READ
from halal_trader.compliance.exclusions import DENIED, NEEDS_A_BOARD, NON_ALCOHOLIC_2080


def _f(**kw: object) -> Fundamentals:
    base: dict[str, object] = dict(
        symbol="CO",
        sic=6798,
        shares_outstanding=1_000.0,
        price=100.0,
        interest_bearing_debt=10_000.0,
        cash_and_securities=20_000.0,
        interest_income=100.0,
        revenue=50_000.0,
    )
    base.update(kw)
    return Fundamentals(**base)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    ("cik", "sic", "fragment"),
    [
        (1070750, 6798, "hotel REIT"),  # HST
        (1040829, 6798, "Gaylord"),  # RHP
        (1090425, 6798, "billboard advertising"),  # LAMR
        (16918, 2080, "beer, wine and spirits"),  # STZ
        (1705696, 6798, "casino"),  # VICI
        (1428336, 7389, "HSA"),  # HQY
        (884887, 4400, "casino operations"),  # RCL
        (1513761, 4400, "casino operations"),  # NCLH
        (815097, 4400, "bars and lounges"),  # CCL
        (1069258, 3760, "military drones"),  # KTOS
        (1501585, 3730, "warships"),  # HII
        (26324, 3590, "weapons"),  # CW
        (1671933, 7370, "adverts"),  # TTD
        (1590955, 7372, "interest"),  # PAYC
        (1573516, 5500, "nicotine"),  # MUSA
        # These failed on a number alone, and would have passed the evening it moved.
        (1635327, 7370, "betting"),  # FLUT
        (840489, 5900, "pawnshops"),  # FCFS
        (16058, 7373, "electronic warfare"),  # CACI
        (748268, 7372, "drones"),  # RCAT
    ],
)
def test_named_companies_fail_on_activity_whatever_their_ratios(
    cik: int, sic: int, fragment: str
) -> None:
    r = screen(_f(cik=cik, sic=sic))
    assert r.verdict == "not_halal"
    assert r.reasons[0].startswith("business activity") and fragment in r.reasons[0]
    assert DENIED[cik][0] in r.reasons[0]  # the filer's name is on the record


def test_the_deny_list_wins_even_without_an_industry_code() -> None:
    assert screen(_f(cik=1070750, sic=None)).verdict == "not_halal"


@pytest.mark.parametrize("cik", sorted(NON_ALCOHOLIC_2080))
def test_named_soft_drink_makers_under_sic_2080_face_only_the_ratios(cik: int) -> None:
    assert prohibited_activity(2080, cik) is None
    assert screen(_f(cik=cik, sic=2080)).verdict == "halal"


def test_any_other_sic_2080_filer_is_excluded_as_possibly_alcoholic() -> None:
    r = screen(_f(cik=835403, sic=2080))  # Diageo files under 2080 too
    assert r.verdict == "not_halal" and "2080" in r.reasons[0]
    assert screen(_f(cik=None, sic=2080)).verdict == "not_halal"
    assert prohibited_activity(2086) is None  # bottled & canned soft drinks: a code of its own


def test_all_tobacco_manufacturing_codes_are_excluded() -> None:
    for sic in (2100, 2111, 2121, 2131, 2141):
        assert prohibited_activity(sic) == "tobacco products"


def test_every_entry_names_its_company_and_reason_and_no_company_is_on_two_lists() -> None:
    assert all(name and reason for name, reason in (*DENIED.values(), *NEEDS_A_BOARD.values()))
    lists: list[set[int | None]] = [set(DENIED), set(NEEDS_A_BOARD), set(READ)]
    assert sum(map(len, lists)) == len(set().union(*lists))
    assert not set(NON_ALCOHOLIC_2080) & (set(DENIED) | set(NEEDS_A_BOARD))


def _reports() -> str:
    """Every page of docs/halal_reads/: a company is found there by its filer's number, in
    the link to the report that was read."""
    pages = sorted(Path(__file__).parents[1].joinpath("docs/halal_reads").glob("*.md"))
    return "\n".join(page.read_text() for page in pages)


def test_every_named_company_can_be_looked_up_in_what_was_read() -> None:
    read = _reports()
    missing = {name for cik, (name, _) in NEEDS_A_BOARD.items() if f"/data/{cik}/" not in read}
    assert not missing


def test_no_company_counts_as_read_whose_report_nobody_opened() -> None:
    """On 22 December 2026 the list held 299 companies that had only been looked at by
    name and industry, and the operator was told their reports had been read."""
    read = _reports()
    assert not {name for cik, name in READ.items() if f"/data/{cik}/" not in read}


def test_a_company_with_a_forbidden_part_is_named_whatever_its_code() -> None:
    assert "guided bombs" in (
        mixed_activity(3620, 108312) or ""
    )  # Woodward, "electrical apparatus"
    assert "Taser" in (mixed_activity(3480, 1069183) or "")  # its own words before the code's
    assert mixed_activity(3620, 1) is None
    assert screen(_f(cik=108312, sic=3620)).verdict == "halal"  # a fund may still hold it
