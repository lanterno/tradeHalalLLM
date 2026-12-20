"""The open-gainers test: what the rule reads at 09:50, what it buys and how it judges."""

from __future__ import annotations

from datetime import UTC, date, datetime, time, timedelta
from types import SimpleNamespace
from typing import Any

import pytest

from halal_trader.market_hours import MARKET_TZ
from halal_trader.research import open_gainers as og

DAY = date(2019, 3, 5)


def bars(prices: dict[time, float], volume: float = 100_000.0) -> list[dict[str, object]]:
    """5-minute bars from 09:30 to 15:55; a bar's open is the close before it."""
    out: list[dict[str, object]] = []
    last = None
    t = datetime.combine(DAY, time(9, 30), MARKET_TZ)
    price = prices[time(9, 30)]
    while t.time() < time(16, 0):
        price = prices.get(t.time(), price)
        out.append(
            {
                "t": t.astimezone(UTC).isoformat().replace("+00:00", "Z"),
                "o": last if last is not None else price,
                "c": price,
                "v": volume,
            }
        )
        last = price
        t += timedelta(minutes=5)
    return out


def test_the_rule_reads_09_50_and_noon() -> None:
    raw = bars({time(9, 30): 10.0, time(9, 45): 11.0, time(9, 50): 11.5, time(11, 55): 12.0})
    n = og.name_of("ABC", raw, previous_close=10.0)
    assert n is not None
    assert n.price == 11.0  # the close of the 09:45 bar: the last trade before 09:50
    assert n.move == pytest.approx(0.10)
    assert n.entry == 11.0  # the open of the 09:50 bar
    assert n.exits[og.NOON] == 12.0  # the close of the 11:55 bar
    assert n.volume == 4 * 100_000  # 09:30, 09:35, 09:40, 09:45
    assert n.gross() == pytest.approx(12 / 11 - 1)


def test_extended_hours_bars_are_not_the_session() -> None:
    raw = bars({time(9, 30): 10.0})
    early = datetime.combine(DAY, time(8, 0), MARKET_TZ).astimezone(UTC)
    raw.insert(0, {"t": early.isoformat().replace("+00:00", "Z"), "o": 50, "c": 50, "v": 1e9})
    n = og.name_of("ABC", raw, previous_close=10.0)
    assert n is not None and n.price == 10.0 and n.volume == 4 * 100_000


def test_no_bar_after_the_signal_is_no_trade() -> None:
    raw = [b for b in bars({time(9, 30): 10.0}) if b["t"] < "2019-03-05T14:50"]
    assert og.name_of("ABC", raw, previous_close=10.0) is None


def name(
    symbol: str, move: float, *, noon: float = 0.0, dollars: float = 50e6, **kw: Any
) -> og.Name:
    exits = dict.fromkeys(og.EXITS, 10.0 * (1 + noon))
    return og.Name(
        symbol=symbol,
        move=move,
        price=kw.get("price", 10.0),
        dollars=dollars,
        volume=kw.get("volume", 1000.0),
        entry=10.0,
        exits=exits,
    )


@pytest.mark.parametrize(
    ("dollars", "cost"), [(25e6, 0.0007), (20e6, 0.0007), (6e6, 0.0015), (1e6, 0.0030)]
)
def test_cost_follows_the_dollars_traded(dollars: float, cost: float) -> None:
    assert name("A", 0.1, dollars=dollars).cost == cost


def test_eligibility_floors() -> None:
    assert og.eligible(name("A", 0.1))
    assert not og.eligible(name("A", 0.1, price=4.99))
    assert not og.eligible(name("A", 0.1, dollars=999_999))
    assert not og.eligible(name("A", 3.0))  # +300%: a reused ticker or a bad print


def test_top_losers_and_in_play() -> None:
    d = og.Day(
        DAY,
        [name("A", 0.20), name("B", 0.10), name("C", 0.05), name("D", -0.08), name("E", 0.01)],
        rvol={"C": 9.0, "E": 5.0, "A": 1.0, "D": 20.0},
    )
    assert [n.symbol for n in d.picks("TOP")] == ["A", "B", "C"]
    assert [n.symbol for n in d.picks("LOSERS", 1)] == ["D"]
    # risers only (D fell), by relative volume; B has no history yet
    assert [n.symbol for n in d.picks("IN_PLAY")] == ["C", "E", "A"]


def test_a_session_is_one_draw_net_of_both_sides() -> None:
    d = og.Day(DAY, [name("A", 0.2, noon=0.02), name("B", 0.1, noon=-0.01)], rvol={})
    (only,) = og.series([d], "TOP", top=2)
    assert only == pytest.approx((0.02 + -0.01) / 2 - 2 * 0.0007)
    # too few eligible names: the session is not counted
    assert og.series([d], "TOP", top=3) == []
    (ex,) = og.series([d], "TOP", top=1, excess=True)
    assert ex == pytest.approx(0.02 - 2 * 0.0007 - 0.005)


def test_relative_volume_waits_for_twenty_sessions() -> None:
    sessions = {
        DAY + timedelta(days=i): {"A": name("A", 0.1, volume=100.0 if i < 20 else 300.0)}
        for i in range(21)
    }
    days = og.days_of(sessions)
    assert days[19].rvol == {}
    assert days[20].rvol["A"] == pytest.approx(3.0)


def test_each_window_is_judged_on_its_own() -> None:
    def s(mean: float, t: float) -> og.Summary:
        return og.Summary("TOP3 net", 100, mean, t, 0.5, 1.0, -0.1)

    assert og.verdict(s(0.001, 2.5)) == "supported"
    assert og.verdict(s(-0.001, -2.5)) == "refuted"
    assert og.verdict(s(0.001, 1.9)) == "inconclusive"
    assert og.verdict(s(-0.001, -1.9)) == "inconclusive"


def test_the_tech_window_ranks_tech_among_itself() -> None:
    old = og.Day(date(2022, 6, 1), [name("A", 0.1)], rvol={})
    tech = name("CHIP", 0.05, noon=0.01)
    tech = og.Name(
        **{**{f: getattr(tech, f) for f in og.Name.__slots__}, "sector": "Semiconductors"}
    )
    d = og.Day(date(2024, 6, 3), [name("BANKY", 0.5, noon=-0.2), tech], rvol={})
    w = og.windows([old, d])
    assert [x.day for x in w["5y"]] == [old.day, d.day]
    assert [x.day for x in w["3y"]] == [d.day]
    (only,) = w["3y tech"]
    assert [n.symbol for n in only.picks("TOP", 1)] == ["CHIP"]
    assert only.average() == pytest.approx(0.01)


def test_each_session_uses_the_screen_dated_before_it() -> None:
    screens = {date(2019, 3, 31): {"NEW": "Retail"}, date(2018, 12, 31): {"OLD": "Energy"}}
    u = og.universes(screens, [date(2019, 3, 29), date(2019, 4, 1), date(2018, 12, 31)])
    assert u == {date(2019, 3, 29): {"OLD": "Energy"}, date(2019, 4, 1): {"NEW": "Retail"}}


async def test_load_compares_a_session_with_the_close_before_it(monkeypatch: Any) -> None:
    async def all_screens(_engine: Any) -> dict[date, list[Any]]:
        return {
            date(2019, 2, 28): [
                SimpleNamespace(
                    symbol="ABC",
                    verdict="halal",
                    sic_description="SEMICONDUCTORS & RELATED DEVICES",
                )
            ]
        }

    monkeypatch.setattr("halal_trader.halal.strict.all_screens", all_screens)
    asked: dict[str, Any] = {}

    class Market:
        async def minute_bars_many(self, symbols: Any, **kw: Any) -> dict[str, Any]:
            asked.update(kw)
            return {"ABC": bars({time(9, 30): 10.0, time(9, 45): 11.0})}

        async def daily_bars(self, symbols: Any, **kw: Any) -> list[Any]:
            asked["daily"] = kw["adjustment"]
            return [SimpleNamespace(symbol="ABC", day=date(2019, 3, 4), close=10.0)]

    out = await og.load(None, Market(), start=DAY, end=DAY)  # type: ignore[arg-type]
    assert out[DAY]["ABC"].move == pytest.approx(0.10)
    assert out[DAY]["ABC"].sector == "Semiconductors"
    assert asked["adjustment"] == "split" and asked["daily"] == "split"
    assert asked["timeframe"] == "5Min"
