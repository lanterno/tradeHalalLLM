"""The halal tech holding test (research/tech_holding.py), by hand on small markets."""

from datetime import date, timedelta

import numpy as np
import pytest

from halal_trader.research import tech_holding as th

NAN = float("nan")


def market(close, opens=None, cost=0.0, good=None, start=date(2024, 1, 1)):
    close = np.array(close, dtype=float)
    opens = close if opens is None else np.array(opens, dtype=float)
    good = np.ones(close.shape, dtype=bool) if good is None else np.array(good)
    days = [start + timedelta(days=i) for i in range(len(close))]
    symbols = [f"S{j}" for j in range(close.shape[1])]
    return th.Market(
        days, symbols, close, th.fills(opens, close), np.full(close.shape, cost), good, good
    )


def test_costs_by_dollars_traded():
    got = th.costs(np.array([200e6, 100e6, 50e6, 6e6, NAN]))
    assert got.tolist() == [0.0007, 0.0007, 0.0015, 0.0030, 0.0030]


def test_a_name_whose_bars_end_is_sold_at_its_last_close():
    fill = th.fills(
        np.array([[10.0], [11.0], [NAN], [NAN]]), np.array([[10.5], [12.0], [NAN], [NAN]])
    )
    assert fill[:, 0].tolist() == [10.0, 11.0, 12.0, 12.0]


def test_the_gainer_is_bought_at_the_next_open_and_never_earns_its_signal_day():
    # S0 jumps 50% on day 1; a buyer at day 2's open gets only day 2 -> 3
    close = [[10, 10], [15, 10], [15, 10], [18, 10], [18, 10]]
    m = market(close, cost=0.001)
    r = th.staggered(m, hold=1, top=1)
    assert r[1] == 0.0
    assert r[2] == pytest.approx(18 / 15 - 1 - 0.002)  # in and out, both paid


def test_a_staggered_book_puts_a_part_in_each_day():
    # S0 gains most every day by a constant 10%; S1 is flat
    close = [[10 * 1.1**t, 10] for t in range(12)]
    r = th.staggered(market(close), hold=5, top=1)
    assert r[2] == pytest.approx(0.1 / 5)  # one part in
    assert r[8] == pytest.approx(0.1)  # all five in


def test_the_future_does_not_change_an_earlier_return():
    rng = np.random.default_rng(1)
    close = 10 * np.cumprod(1 + rng.normal(0, 0.02, (60, 8)), axis=0)
    bent = close.copy()
    bent[40:] *= rng.uniform(0.5, 2, (20, 8))
    a, b = (th.staggered(market(c), hold=5) for c in (close, bent))
    assert np.allclose(a[:39], b[:39])
    a, b = (th.monthly(market(c), lambda t: [0, 1]) for c in (close, bent))
    assert np.allclose(a[:39], b[:39])


def test_a_monthly_book_starts_after_the_month_ends_and_pays_on_changes_only():
    close = np.full((70, 2), 10.0)
    m = market(close, cost=0.001)
    r = th.monthly(m, lambda t: [0])
    paid = np.flatnonzero(r)
    assert [m.days[t] for t in paid] == [date(2024, 2, 1)]  # bought once, then kept
    assert r[paid[0]] == pytest.approx(-0.001)


def test_one_share_class_per_company_the_most_traded():
    got = th.one_class(
        np.array([True, True, True, False]), np.array([5.0, 9.0, 1.0, 99.0]), [7, 7, 8, 7]
    )
    assert got.tolist() == [False, True, True, False]


def test_only_allowed_names_are_chosen():
    score = np.array([0.5, NAN, 0.4, 0.3])
    assert th.choose(score, np.array([False, True, True, True]), 3) == [2, 3]


def test_the_verdict_needs_both_windows():
    def at(t):
        return th.Line(1, 1.0, 0.0, 0.0, 0.0, t)

    assert th.verdict({"5y": at(2.5), "3y": at(2.4)}) == "supported"
    assert th.verdict({"5y": at(3.0), "3y": at(2.3)}) == "inconclusive"
    assert th.verdict({"5y": at(-2.5), "3y": at(-3.0)}) == "refuted"
