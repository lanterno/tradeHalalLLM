"""The day the inputs were repaired: set by the operator, and every score cut at it."""

from __future__ import annotations

from datetime import date
from types import SimpleNamespace

import pytest

from halal_trader.core.repair import WHY, Repair, repair

DAY = date(2027, 1, 4)


def _settings(said: str) -> SimpleNamespace:
    return SimpleNamespace(inputs_repaired_on=said)


def test_until_it_is_set_nothing_is_cut_and_the_scores_say_so() -> None:
    mark = repair(_settings(""))
    assert mark == Repair(None)
    assert [p.name for p in mark.periods()] == ["all"]
    assert mark.split([DAY], lambda d: d) == {} and mark.by_session([(DAY, 0.1)]) == {}
    assert mark.side(DAY) is None and "no day set" in mark.line("agent")


def test_a_day_that_cannot_be_read_is_said_and_stops_nothing() -> None:
    mark = repair(_settings("4 January"))
    assert mark.on is None and "4 January" in mark.line("agent")
    assert "not told apart" in mark.line("picks")


def test_the_day_itself_is_the_first_after() -> None:
    mark = repair(_settings(" 2027-01-04 "))
    _, before, after = mark.periods()
    eve = date(2027, 1, 3)
    assert before.holds(eve) and not before.holds(DAY)
    assert after.holds(DAY) and not after.holds(eve)
    assert (mark.side(eve), mark.side(DAY)) == ("before", "after")
    assert all("2027-01-04" in mark.line(whose) for whose in WHY)


def test_a_sides_mean_and_t_come_from_its_own_sessions() -> None:
    days = [(date(2027, 1, 1), 0.03), (DAY, 0.01), (date(2027, 1, 5), 0.03)]
    got = Repair(DAY).by_session(days)
    assert got["before"] == {"sessions": 1, "mean": 0.03, "t": None}
    assert got["after"]["sessions"] == 2 and got["after"]["mean"] == pytest.approx(0.02)
    assert got["after"]["t"] == pytest.approx(2.0)
