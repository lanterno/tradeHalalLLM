"""The whole market's tape (trading/tape.py): what it says, how old, and when it can't."""

from __future__ import annotations

import asyncio
from datetime import date, datetime, time, timedelta
from typing import Any

import pytest

from halal_trader.data.alpaca_market import DailyBar
from halal_trader.market_hours import MARKET_TZ, trading_days_back
from halal_trader.research.intraday_entry import observations, sessions_of
from halal_trader.trading.tape import Tape, TapeReader, from_daily

TODAY = date(2026, 12, 23)
OPEN = datetime.combine(TODAY, time(9, 30), MARKET_TZ)


def _bar(at: datetime, price: float, volume: float) -> dict[str, Any]:
    return {
        "t": at.isoformat(),
        "o": price,
        "h": price + 1,
        "l": price - 1,
        "c": price,
        "v": volume,
    }


def _quarters(day: date, volume: float = 1500.0) -> list[dict[str, Any]]:
    start = datetime.combine(day, time(9, 30), MARKET_TZ)
    return [_bar(start + timedelta(minutes=15 * k), 100.0, volume) for k in range(26)]


class _Market:
    """Alpaca's two reads: twenty even sessions, then today minute by minute."""

    def __init__(self, *, price: Any = lambda minute: 100.0, volume: float = 100.0) -> None:
        self.price, self.volume = price, volume
        self.fail: set[str] = set()
        self.asked: list[tuple[str, datetime]] = []
        self.days = trading_days_back(TODAY - timedelta(days=1), 25)

    async def daily_bars(self, symbols: Any, *, start: date, adjustment: Any = "raw") -> Any:
        assert adjustment == "split"
        if "daily" in self.fail:
            raise RuntimeError("down")
        return [
            DailyBar(s, d, 99, 101, 98, 100 + i, 1e6, None, None)
            for s in symbols
            for i, d in enumerate([*self.days[-6:], TODAY])
        ]

    async def minute_bars_many(
        self, symbols: Any, *, start: Any, end: Any, timeframe: Any = "1Min", adjustment: Any = ""
    ) -> dict[str, list[dict[str, Any]]]:
        self.asked.append((timeframe, end))
        if timeframe in self.fail:
            raise RuntimeError("down")
        if timeframe == "15Min":
            return {s: [b for d in self.days for b in _quarters(d)] for s in symbols}
        # Alpaca gives every bar that starts by ``end``.
        count = int((end - OPEN) / timedelta(minutes=1)) + 1
        return {
            s: [_bar(OPEN + timedelta(minutes=m), self.price(m), self.volume) for m in range(count)]
            for s in symbols
        }


async def _read(market: _Market, hour: int, minute: int) -> Tape:
    now = datetime.combine(TODAY, time(hour, minute, 5), MARKET_TZ)
    return await TapeReader(market).read(["AAPL"], now=now, daily={})


async def test_today_so_far_from_whole_minutes_and_marked_with_its_age() -> None:
    tape = await _read(_Market(price=lambda m: 100 + m), 10, 36)
    aapl = tape.of("AAPL")
    assert tape.through == datetime.combine(TODAY, time(10, 21), MARKET_TZ)
    assert (aapl.open, aapl.last, aapl.high, aapl.low) == (100, 150, 151, 99)
    # The prices at 09:45, 10:00 and 10:15: the last minute before each.
    assert aapl.quarters == (114, 129, 144)
    assert tape.quarter() == datetime.combine(TODAY, time(10, 15), MARKET_TZ)
    assert tape.prev_close("AAPL") == 105  # yesterday's, not today's unfinished bar
    assert "SPY" in tape.names


async def test_the_volume_is_measured_as_the_test_the_prompt_quotes_measured_it() -> None:
    market = _Market(price=lambda m: 100 + m / 20, volume=130.0)
    tape = await _read(market, 10, 31)  # read to 10:16: the quarter to 10:15 is finished
    past = sessions_of([b for d in market.days for b in _quarters(d)])
    today = sessions_of(
        [
            _bar(
                OPEN + timedelta(minutes=15 * k),
                100.0 if k == 0 else market.price(15 * k + 14),
                130.0 * 15,
            )
            for k in range(26)
        ]
    )
    [tested] = [
        o
        for o in observations({"AAPL": past | today, "SPY": past | today}, {TODAY: ["AAPL"]})
        if o.day == TODAY and o.bar == 3  # decided at 10:15
    ]
    assert tape.of("AAPL").volume_ratio == pytest.approx(tested.rvol)
    price = tape.of("AAPL").quarters[-1]
    assert price is not None and price / 100 - 1 == pytest.approx(tested.move)
    assert tape.chased("AAPL", price) is True


@pytest.mark.parametrize(
    ("price", "volume", "chased"),
    [
        (100.6, 130.0, True),
        (100.4, 130.0, False),  # not up 0.5% since the open
        (100.6, 90.0, False),  # on less volume than usual
        (None, 130.0, None),
    ],
)
async def test_chased_needs_both_halves(
    price: float | None, volume: float, chased: bool | None
) -> None:
    tape = await _read(_Market(volume=volume), 10, 31)
    assert tape.chased("AAPL", price) is chased


@pytest.mark.parametrize(("hour", "minute"), [(9, 30), (9, 45)])
async def test_the_first_looks_know_yesterday_and_not_today(hour: int, minute: int) -> None:
    market = _Market()
    tape = await _read(market, hour, minute)
    assert tape.through is None and not tape.unread
    assert tape.prev_close("AAPL") == 105
    assert tape.of("AAPL").open is None and tape.chased("AAPL", 200) is None
    # Nor does it wait for 45 days of volume that none of its lines can use.
    assert market.asked == []


async def test_the_usual_volume_is_read_after_the_first_look_for_the_coming_ones() -> None:
    market = _Market()
    reader = TapeReader(market)
    await reader.prepare()  # before any look there is nothing to prepare
    assert market.asked == []
    await reader.read(["AAPL"], now=OPEN, daily={})
    await reader.prepare()
    assert [t for t, _ in market.asked] == ["15Min"]
    tape = await reader.read(["AAPL"], now=OPEN + timedelta(minutes=30, seconds=5), daily={})
    assert [t for t, _ in market.asked] == ["15Min", "1Min"]
    assert tape.of("AAPL").volume_ratio is not None


async def test_a_usual_volume_that_hangs_costs_only_itself(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class _Hangs(_Market):
        async def minute_bars_many(self, symbols: Any, **kw: Any) -> Any:
            if kw.get("timeframe") == "15Min":
                await asyncio.sleep(3600)
            return await super().minute_bars_many(symbols, **kw)

    monkeypatch.setattr("halal_trader.trading.tape._USUAL_TIMEOUT_S", 0.01)
    async with asyncio.timeout(5):
        tape = await _read(_Hangs(), 10, 36)
    assert not tape.unread
    assert tape.of("AAPL").open == 100 and tape.of("AAPL").volume_ratio is None


async def test_the_ten_oclock_look_has_the_first_quarter() -> None:
    tape = await _read(_Market(), 10, 0)
    assert len(tape.of("AAPL").quarters) == 1


async def test_a_failure_is_not_known_and_never_nought() -> None:
    market = _Market()
    market.fail = {"1Min"}
    tape = await _read(market, 10, 36)
    assert tape.unread and tape.through is None and tape.prev_close("AAPL") == 105

    market.fail = {"15Min"}
    tape = await _read(market, 10, 36)
    assert tape.of("AAPL").open == 100 and tape.of("AAPL").volume_ratio is None
    assert tape.chased("AAPL", 200) is None


async def test_the_past_is_read_once_a_day_and_again_only_after_a_failure() -> None:
    market = _Market()
    reader = TapeReader(market)
    market.fail = {"daily"}
    now = OPEN + timedelta(hours=1)
    await reader.read(["AAPL"], now=now, daily={})
    market.fail = set()
    for _ in range(3):
        await reader.read(["AAPL"], now=now, daily={})
    assert [t for t, _ in market.asked].count("15Min") == 1


def test_a_close_older_than_the_last_session_is_not_the_previous_close() -> None:
    def tape(newest: str) -> Tape:
        bars = [{"t": f"{newest}T05:00:00Z", "o": 1, "h": 1, "l": 1, "c": 134.93, "v": 1}]
        return from_daily({"NVDA": {"bars": {"NVDA": bars}}}, today=TODAY)

    assert tape("2026-12-22").prev_close("NVDA") == 134.93
    assert tape("2026-12-21").prev_close("NVDA") is None
    assert tape("2026-12-23").prev_close("NVDA") is None  # today's own unfinished bar
