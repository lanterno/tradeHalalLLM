"""The size of a buy is the smallest of every limit, and a refusal names the limit."""

from __future__ import annotations

import pytest

from halal_trader.agent.reins import BookState, Held, Refused, check_room, check_stop, size
from halal_trader.config import AgentSettings

LIMITS = AgentSettings()


def book(held: list[Held] | None = None, **changes: float) -> BookState:
    values = {"equity": 100_000.0, "cash": 100_000.0, "buys_today": 0, "day_start_equity": 1e5}
    return BookState(held=held or [], **(values | changes))  # type: ignore[arg-type]


def sized(state: BookState, *, weight: float = 50.0, stop: float = 92.0, sector: str = "Tech"):
    return size(state, sector=sector, price=100.0, stop=stop, weight_pct=weight, limits=LIMITS)


def test_the_stop_distance_sets_the_size_when_risk_is_the_tightest_limit() -> None:
    got = sized(book(), stop=86.0)  # 14% away: 1% of equity is $7,143
    assert got.at_risk == pytest.approx(1_000, abs=0.01)
    assert "risk-per-trade" in got.bound_by


def test_no_position_is_larger_than_the_limit_however_tight_its_stop() -> None:
    assert sized(book(), stop=97.0).notional == pytest.approx(15_000, abs=0.01)


def test_what_was_asked_for_is_never_exceeded() -> None:
    assert sized(book(), weight=2.0).notional == pytest.approx(2_000, abs=0.01)


def test_open_risk_leaves_less_room_for_the_next_buy() -> None:
    risky = Held("X", "Other", 450, 100.0, 90.0)  # $4,500 at risk of the $5,000 allowed
    got = sized(book([risky], cash=55_000.0), stop=90.0)
    assert got.at_risk == pytest.approx(500, abs=0.01)


def test_a_winner_whose_stop_passed_its_price_frees_its_risk() -> None:
    assert Held("X", None, 10, 100.0, 101.0).at_risk == 0


def test_one_sector_cannot_take_the_whole_book() -> None:
    tech = [Held(s, "Tech", 140, 100.0, 99.0) for s in ("X", "Y", "Z")]  # 42%
    assert sized(book(tech, cash=58_000.0), stop=97.0).notional == pytest.approx(3_000, abs=0.01)


def test_only_the_accounts_own_cash_is_spent_and_some_is_kept() -> None:
    assert sized(book(cash=5_000.0)).notional == pytest.approx(4_000, abs=0.01)
    with pytest.raises(Refused, match="cash available"):
        sized(book(cash=1_200.0))


def test_ten_dollars_can_still_be_invested() -> None:
    got = sized(book(equity=10.0, cash=10.0, day_start_equity=10.0), stop=95.0)
    assert got.notional == pytest.approx(1.5, abs=0.01)


@pytest.mark.parametrize("stop", [99.0, 80.0, 101.0])
def test_a_stop_too_near_too_far_or_above_the_price_is_refused(stop: float) -> None:
    with pytest.raises(Refused, match="stop"):
        check_stop(100.0, stop, LIMITS)


@pytest.mark.parametrize(
    ("state", "why"),
    [
        (book([Held("AAA", None, 1, 100, 90)]), "already held"),
        (book(equity=97_900.0), "today"),
        (book(buys_today=3), "buys were made"),
        (book([Held(str(i), None, 1, 100, 90) for i in range(8)]), "positions are open"),
        (book(equity=0.0), "no equity"),
    ],
)
def test_limits_that_do_not_depend_on_size(state: BookState, why: str) -> None:
    with pytest.raises(Refused, match=why):
        check_room(state, "AAA", LIMITS)
