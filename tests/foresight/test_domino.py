"""Who depends on whom: only links a report really names, only from the day it was filed."""

from __future__ import annotations

from datetime import UTC, date, datetime, timedelta

import numpy as np
import pytest

from halal_trader.foresight import links
from halal_trader.foresight.domino import GOOD_FOR, Names, Report, chains

BODY = """Our business is seasonal.
In fiscal 2021, Walmart accounted for 31% of our net sales, and no other customer exceeded 10%.
We rely on Foxlink Industries as the sole source of our power modules.
Competition is intense."""


def test_the_passages_hold_the_lines_that_name_someone() -> None:
    found = " ".join(links.passages(BODY))
    assert "Walmart accounted for 31%" in found and "Foxlink" in found


def test_a_link_without_its_words_in_the_report_is_thrown_away() -> None:
    found = links.passages(BODY)
    good = {
        "company": "Walmart Inc.",
        "role": "customer",
        "share_pct": 31,
        "quote": "Walmart accounted for 31% of our net sales",
    }
    invented = good | {"company": "Target", "quote": "Target accounted for 12% of our net sales"}
    borrowed = good | {"company": "Target"}  # real words, another company's
    kept, dropped = links.checked([good, invented, borrowed, good], found)
    assert [(k.company, k.share_pct) for k in kept] == [("Walmart Inc.", 31.0)] and dropped == 2


def test_names_become_tickers_only_when_sure() -> None:
    names = Names(
        [("WMT", "Walmart"), ("DUK", "Duke"), ("DUK", "Duke Energy"), ("NKE", "Nike")]
        + [("ACAD", "Acadia"), ("ACHC", "Acadia")]
    )
    assert names.ticker("Wal-Mart Stores, Inc. (and its affiliates)") == "WMT"
    assert names.ticker("The Nike Company") == "NKE"
    assert names.ticker("Duke Energy Corporation") == "DUK"
    assert names.ticker("Duke University") is None
    assert names.ticker("Acadia") is None  # two companies answer to it


def _world(days: int = 400):  # type: ignore[no-untyped-def]
    symbols = ["SPY", "MAKER", "PART", "CHIP"]  # CHIP sells to PART, PART sells to MAKER
    calendar = [date(2020, 1, 1) + timedelta(days=k) for k in range(days)]
    close = np.full((4, days), 100.0, dtype=np.float32)
    close[1, 50:] = 120.0  # the maker jumps 20%
    names = Names([("MAKER", "Maker"), ("PART", "Part"), ("CHIP", "Chip")])
    return symbols, calendar, close, names


def _report(symbol: str, customer: str, day: date) -> Report:
    at = datetime(day.year, day.month, day.day, 15, tzinfo=UTC)
    return Report(symbol, at, ((customer, "customer", 40.0),))


def test_a_shock_travels_one_step_and_then_two() -> None:
    symbols, days, close, names = _world()
    told = [_report("PART", "Maker", days[10]), _report("CHIP", "Part", days[10])]
    got = chains(told, names, symbols, close, days, ["MAKER", "PART", "CHIP"])
    assert got["customers_5"][1, 52] == pytest.approx(20.0)
    assert got["customers_5"][2, 52] == pytest.approx(0.0)  # its own customer has not moved
    assert got["chain_5"][2, 52] == pytest.approx(20.0)  # its customer's customer has
    assert got["suppliers_5"][0, 52] == pytest.approx(0.0)
    assert np.isnan(got["customers_5"][0]).all()  # no report names a customer of the maker


def test_a_link_is_unknown_before_its_report_and_after_it_goes_stale() -> None:
    symbols, days, close, names = _world()
    got = chains([_report("PART", "Maker", days[30])], names, symbols, close, days, ["PART"])
    known = np.flatnonzero(np.isfinite(got["customers_20"][0]))
    assert known[0] == 30 and known[-1] == 30 + GOOD_FOR


def test_a_newer_report_replaces_the_old_one() -> None:
    symbols, days, close, names = _world()
    told = [_report("PART", "Maker", days[10]), _report("PART", "Chip", days[40])]
    got = chains(told, names, symbols, close, days, ["PART"])
    assert got["customers_5"][0, 52] == pytest.approx(0.0)


def test_two_companies_that_sell_to_each_other_do_not_feel_themselves() -> None:
    symbols, days, close, names = _world()
    told = [_report("MAKER", "Part", days[10]), _report("PART", "Maker", days[10])]
    got = chains(told, names, symbols, close, days, ["MAKER"])
    assert np.isnan(got["chain_5"][0, 52])
