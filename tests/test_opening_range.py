"""The opening-range test: who is in play, when a long fills, where it comes out."""

from __future__ import annotations

from datetime import date, time

import pytest

from halal_trader.research import open_gainers as og
from halal_trader.research import opening_range as orb

DAY = date(2024, 6, 5)


def bar(at: str, o: float, h: float, low: float, c: float, v: float = 1000.0) -> og.Bar:
    hh, mm = (int(x) for x in at.split(":"))
    return og.Bar(time(hh, mm), o, h, low, c, v)


def cand(bars: list[og.Bar], **kw: object) -> orb.Candidate:
    base = dict(
        symbol="ABC",
        sector="Semiconductors",
        bars=bars,
        previous_close=100.0,
        atr=5.0,
        volume=2_000_000.0,
        rvol=3.0,
    )
    base.update(kw)
    return orb.Candidate(**base)  # type: ignore[arg-type]


RISING = bar("9:30", 100, 102, 99.5, 101.5)


def test_a_falling_first_bar_is_no_long() -> None:
    first = bar("9:30", 101, 102, 99, 100)
    assert orb.simulate(DAY, cand([first, bar("9:35", 100, 110, 100, 109)])) is None


def test_no_break_no_trade() -> None:
    assert orb.simulate(DAY, cand([RISING, bar("9:35", 101, 101.9, 100, 101)])) is None


def test_a_break_held_to_the_close() -> None:
    bars = [
        RISING,
        bar("9:35", 101.5, 102.5, 101.8, 102.2),  # fills at the level, 102
        bar("11:55", 102.2, 104, 102.1, 103.5),
        bar("15:55", 103.5, 106, 103, 105),
    ]
    t = orb.simulate(DAY, cand(bars))
    assert t is not None and t.entry == 102 and not t.stopped
    assert t.exit == 105 and t.exit_hold == 105
    assert t.exit_noon == 103.5  # the close of the 11:55 bar, which ends at noon


def test_a_gap_over_the_level_fills_at_the_open() -> None:
    bars = [RISING, bar("9:35", 103, 104, 102.9, 103.5), bar("9:40", 103.5, 104, 103, 103.8)]
    t = orb.simulate(DAY, cand(bars))
    assert t is not None and t.entry == 103


def test_the_fill_bar_can_stop_it_the_worse_order_assumed() -> None:
    # stop is 102 - 0.5 = 101.5; the fill bar traded down to 101.4
    bars = [RISING, bar("9:35", 101.6, 102.5, 101.4, 102.4), bar("9:40", 102.4, 108, 102, 107)]
    t = orb.simulate(DAY, cand(bars))
    assert t is not None and t.stopped and t.exit == 101.5
    assert t.exit_hold == 107  # without the stop it would have stayed in


def test_a_later_gap_through_the_stop_sells_at_the_open() -> None:
    bars = [
        RISING,
        bar("9:35", 101.6, 102.5, 101.7, 102.4),
        bar("9:40", 101.0, 101.2, 100.5, 100.8),  # opened under the 101.5 stop
        bar("15:55", 100.8, 104, 100.7, 103.9),
    ]
    t = orb.simulate(DAY, cand(bars))
    assert t is not None and t.stopped and t.exit == 101.0 and t.exit_noon == 101.0


def test_a_fill_after_noon_has_no_noon_trade() -> None:
    bars = [RISING, bar("12:30", 101.5, 102.5, 101.9, 102.3), bar("15:55", 102.3, 103, 102, 102.9)]
    t = orb.simulate(DAY, cand(bars))
    assert t is not None and t.exit_noon is None


@pytest.mark.parametrize(
    ("volume", "price", "cost"),
    [(2_000_000, 50.0, 0.0007), (1_000_000, 20.0, 0.0015), (1_000_000, 10.0, 0.0030)],
)
def test_cost_follows_mean_dollars(volume: float, price: float, cost: float) -> None:
    assert cand([RISING], volume=volume, previous_close=price).cost == cost


def test_eligibility() -> None:
    assert cand([RISING]).eligible()
    assert not cand([RISING], previous_close=4.99).eligible()
    assert not cand([RISING], volume=999_999).eligible()
    assert not cand([RISING], atr=0.49).eligible()
    assert not cand([RISING], rvol=0.99).eligible()


def test_in_play_is_the_twenty_highest_relative_volumes() -> None:
    cs = [cand([RISING], symbol=f"S{i:02}", rvol=1.0 + i) for i in range(25)]
    cs.append(cand([RISING], symbol="LOWVOL", rvol=50.0, volume=10.0))
    picked = orb.in_play(cs)
    assert len(picked) == 20 and picked[0].symbol == "S24" and picked[-1].symbol == "S05"
    other = [cand([RISING], symbol="BANK", sector="Retail", rvol=99.0)]
    assert [c.symbol for c in orb.in_play(other + cs[:2], og.TECH)] == ["S01", "S00"]


def test_history_needs_fourteen_sessions() -> None:
    h = orb.History()
    day = [bar("9:30", 10, 11, 9, 10.5, v=100.0), bar("15:55", 10.5, 12, 10, 11, v=900.0)]
    for _ in range(13):
        h.add("ABC", day, previous_close=10.0)
    assert h.candidate("ABC", "", day, 10.0) is None
    h.add("ABC", day, previous_close=10.0)
    c = h.candidate("ABC", "", [bar("9:30", 10, 11, 9, 10.5, v=300.0)], 10.0)
    assert c is not None
    assert c.atr == pytest.approx(3.0)  # high 12, low 9
    assert c.volume == pytest.approx(1000.0) and c.rvol == pytest.approx(3.0)


def test_the_account_has_twenty_slots() -> None:
    t = orb.Trade(DAY, "A", "", 100, 110, None, 110, False, 0.0007)
    assert orb.account([t]) == pytest.approx((0.10 - 0.0014) / 20)
    assert orb.account([t], how="noon") == 0.0  # it filled after noon
    assert orb.account([]) == 0.0


def test_the_tech_window_uses_its_own_in_play() -> None:
    s1 = orb.Session(date(2022, 3, 1), trades=[], tech=[])
    t = orb.Trade(date(2024, 3, 1), "A", "", 100, 101, 101, 101, False, 0.0)
    s2 = orb.Session(date(2024, 3, 1), trades=[], tech=[t])
    w = orb.windows([s1, s2])
    assert w["5y"]["account net"].sessions == 2
    assert w["3y tech"]["account net"].mean == pytest.approx(0.01 / 20)
    assert w["3y"]["account net"].mean == 0.0
