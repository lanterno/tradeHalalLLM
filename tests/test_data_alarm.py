"""The watchdog's data alarm: did the news, the filings and the answers come?"""

from __future__ import annotations

from datetime import UTC, date, datetime, timedelta
from typing import Any
from zoneinfo import ZoneInfo

import pytest
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncEngine

from halal_trader.core.heartbeat import AGENT_PROCESS, WATCHDOG, beat, read_beats
from halal_trader.notifications.telegram import AlertSink, TelegramNotifier
from halal_trader.web import data_alarm, watchdog
from halal_trader.web.data_alarm import Publisher

ET = ZoneInfo("America/New_York")
WED = date(2026, 12, 2)


def et(d: date, h: int, mi: int = 0) -> datetime:
    return datetime(d.year, d.month, d.day, h, mi, tzinfo=ET)


class Telegram(TelegramNotifier):
    def __init__(self) -> None:
        super().__init__("token", "chat")
        self.up = True
        self.messages: list[str] = []

    async def send(self, message: str, *, parse_mode: str = "HTML", silent: bool = False) -> bool:
        if self.up:
            self.messages.append(message)
        return self.up


async def _news(
    engine: AsyncEngine, day: date, n: int, publisher: str = "fiscal.ai", *, refill: bool = False
) -> None:
    async with engine.begin() as conn:
        await conn.execute(
            text(
                "INSERT INTO events (source, source_id, kind, symbol, published_at, seen_at, "
                "payload) SELECT 'alpaca', :d || '-' || i, 'news', s, :t, :t, "
                "jsonb_build_object('publisher', CAST(:p AS TEXT)) "
                "|| CAST(:more AS JSONB) "
                "FROM generate_series(1, :n) i, unnest(ARRAY['AAPL', 'MSFT']) s"
            ),
            {"d": f"{publisher}{day}", "t": et(day, 11), "p": publisher, "n": n}
            | {"more": '{"backfill": true}' if refill else "{}"},
        )


async def _filings(engine: AsyncEngine, at: datetime) -> None:
    async with engine.begin() as conn:
        await conn.execute(
            text(
                "INSERT INTO backfill_progress (task, unit, items, done_at) "
                "VALUES ('filings-near', :u, 1, :t)"
            ),
            {"u": at.isoformat(), "t": at},
        )


async def _asked(engine: AsyncEngine, day: date, *, failed: int, usable: int) -> None:
    async with engine.begin() as conn:
        for i in range(failed + usable):
            await conn.execute(
                text(
                    "INSERT INTO llm_decisions (timestamp, provider, model, prompt_summary) "
                    "VALUES (:t, 'claude', 'm', :s)"
                ),
                {
                    "t": et(day, 10) + timedelta(minutes=i),
                    "s": "FAILED stocks analysis" if i < failed else "Analyzed 20 symbols",
                },
            )


async def _sat(engine: AsyncEngine, book: str, day: date, status: str = "done") -> None:
    async with engine.begin() as conn:
        await conn.execute(
            text(
                "INSERT INTO agent_sessions (book, kind, trigger, day, started_at, status, model, "
                "prompt_version, turns, input_tokens, output_tokens, cache_read_tokens, "
                "cache_write_tokens, cost_usd, summary) VALUES (:b, 'scheduled', '10:20', :d, :t, "
                ":s, 'm', 'v', 2, 0, 0, 0, 0, 0, :said)"
            ),
            {
                "b": book,
                "d": day,
                "t": et(day, 10, 20),
                "s": status,
                "said": "held" if status == "done" else None,
            },
        )


async def _good_day(engine: AsyncEngine, day: date, *, news: int = 700) -> None:
    await _news(engine, day, news)
    await _filings(engine, et(day, 20, 40))
    await _asked(engine, day, failed=1, usable=1)


async def _pass(engine: AsyncEngine, tg: Telegram, now: datetime) -> list[str]:
    """One watchdog pass, its processes left out: only what the data alarm said."""
    before = len(tg.messages)
    await watchdog.check_once(engine, tg, now=now, sink=AlertSink(tg), agent_budget_usd=75.0)
    return [m for m in tg.messages[before:] if "stopped" not in m]


async def test_a_good_session_is_silent(engine: AsyncEngine) -> None:
    await _good_day(engine, WED)
    assert await _pass(engine, Telegram(), et(date(2026, 12, 3), 2, 5)) == []


async def test_a_lost_publisher_rings_daily_until_it_is_back(engine: AsyncEngine) -> None:
    tg = Telegram()
    await _good_day(engine, WED)
    thu, fri = date(2026, 12, 3), date(2026, 12, 4)
    await _good_day(engine, thu, news=3)
    await _good_day(engine, fri, news=0)

    # Not before 02:00: the evening run may still be bringing it.
    assert await _pass(engine, tg, et(fri, 1, 55)) == []
    (said,) = await _pass(engine, tg, et(fri, 2, 5))
    assert "Only 3 articles from fiscal.ai" in said
    # Once a day, whichever web is running, and through the weekend.
    assert await _pass(engine, tg, et(fri, 23)) == []
    for day in (5, 6, 7):
        (said,) = await _pass(engine, tg, et(date(2026, 12, day), 9))
        assert "No articles from fiscal.ai came for Friday 4 December" in said

    await _good_day(engine, date(2026, 12, 7))
    (said,) = await _pass(engine, tg, et(date(2026, 12, 8), 2, 5))
    assert "No longer true" in said
    assert "data" not in ((await read_beats(engine))[WATCHDOG].detail or {})
    assert await _pass(engine, tg, et(date(2026, 12, 8), 2, 10)) == []


async def test_the_evenings_refill_does_not_hide_a_dead_feed(engine: AsyncEngine) -> None:
    async def verdict() -> data_alarm.Verdict:
        return (await data_alarm.news(engine, WED))["news:fiscal.ai"]

    await _news(engine, WED, 700, refill=True)
    assert "reached the live news feed" in ((await verdict()).trouble or "")
    from halal_trader.core.halt import clear_halt, set_halt

    await set_halt(engine, reason="a pause")  # the feed is not read while halted
    assert (await verdict()).trouble is None and (await verdict()).excused
    await clear_halt(engine)
    await _news(engine, WED, 1, "somebody new")
    assert (await verdict()).trouble is not None
    async with engine.begin() as conn:
        await conn.execute(
            text("UPDATE events SET payload = payload - 'backfill' WHERE source_id LIKE '%-7'")
        )
    assert await verdict() == data_alarm.Verdict("News from fiscal.ai is missing")


async def test_an_excused_session_is_not_a_good_one(engine: AsyncEngine) -> None:
    from halal_trader.core.halt import clear_halt, set_halt

    tg = Telegram()
    await _news(engine, WED, 700)
    await _filings(engine, et(WED, 20, 40))
    await beat(engine, AGENT_PROCESS, {"enabled": True}, now=datetime.now(UTC))
    await _sat(engine, "agent", WED, "failed")
    thu = date(2026, 12, 3)
    assert len(await _pass(engine, tg, et(thu, 2, 5))) == 2  # the day trader, the agent

    await set_halt(engine, reason="looking into it")
    await beat(engine, AGENT_PROCESS, {"enabled": False}, now=datetime.now(UTC))
    assert await _pass(engine, tg, et(thu, 9)) == []
    assert await _pass(engine, tg, et(date(2026, 12, 4), 1)) == []
    await clear_halt(engine)
    await beat(engine, AGENT_PROCESS, {"enabled": True}, now=datetime.now(UTC))
    assert await _pass(engine, tg, et(thu, 9, 30)) == []  # said once that day already

    await _good_day(engine, thu)
    await _sat(engine, "agent", thu)
    said = await _pass(engine, tg, et(date(2026, 12, 4), 2, 5))
    assert len(said) == 2 and all("No longer true" in m for m in said)


async def test_a_message_that_failed_is_not_marked_as_sent(engine: AsyncEngine) -> None:
    tg = Telegram()
    await _good_day(engine, WED, news=0)
    thu = date(2026, 12, 3)
    tg.up = False
    await _pass(engine, tg, et(thu, 2, 5))
    assert "data" not in ((await read_beats(engine))[WATCHDOG].detail or {})
    tg.up = True
    assert len(await _pass(engine, tg, et(thu, 2, 10))) == 1


async def test_one_failed_send_does_not_hold_back_the_same_sink() -> None:
    tg = Telegram()
    sink = AlertSink(tg)
    tg.up = False
    assert await sink.notify("news", "gone") is False
    tg.up = True
    assert await sink.notify("news", "gone") is True
    assert await sink.notify("news", "gone") is False  # now it is limited


@pytest.mark.parametrize(
    ("day", "n", "rings"),
    [
        (date(2026, 11, 16), 156, True),  # Benzinga's last articles
        (date(2026, 11, 27), 156, False),  # a half day
        (date(2026, 12, 28), 156, False),  # the last week of the year
        (date(2026, 12, 24), 0, True),  # quiet, but not that quiet
    ],
)
async def test_the_floor_is_fixed_and_knows_the_quiet_days(
    engine: AsyncEngine, day: date, n: int, rings: bool
) -> None:
    await _news(engine, day, n, "benzinga")
    await _news(engine, day, 700, "somebody new")  # another's articles do not stand in for its own
    got = await data_alarm.news(engine, day, (Publisher("benzinga", 200, 100),))
    assert (got["news:benzinga"].trouble is not None) is rings


async def test_a_holiday_is_not_judged_but_an_open_alarm_still_rings(engine: AsyncEngine) -> None:
    tg = Telegram()
    eve, christmas = date(2026, 12, 24), date(2026, 12, 25)
    await _good_day(engine, eve, news=196)
    for day in (25, 26, 27, 28):  # Friday's silence is Christmas
        assert await _pass(engine, tg, et(date(2026, 12, day), 9)) == []

    async with engine.begin() as conn:
        await conn.execute(text("DELETE FROM events"))
    assert len(await _pass(engine, tg, et(christmas, 9))) == 1


async def test_filings_must_be_read_after_the_close(engine: AsyncEngine) -> None:
    half = date(2026, 11, 27)  # closes at 13:00
    await _filings(engine, et(half, 12, 30))
    assert (await data_alarm.filings(engine, half))["filings"].trouble is not None
    await _filings(engine, et(half, 13, 30))
    assert (await data_alarm.filings(engine, half))["filings"].trouble is None
    # A later reading, whenever it was made, covers the session too.
    assert (await data_alarm.filings(engine, date(2026, 11, 25)))["filings"].trouble is None


async def test_the_day_traders_answers(engine: AsyncEngine) -> None:
    async def trouble(day: date) -> str | None:
        return (await data_alarm.day_trader(engine, day))["answers:day-trader"].trouble

    await _asked(engine, date(2026, 12, 1), failed=26, usable=0)
    await _asked(engine, WED, failed=25, usable=1)
    assert "asked its model 26 times" in (await trouble(date(2026, 12, 1)) or "")
    assert await trouble(WED) is None
    assert "did not ask its model once" in (await trouble(date(2026, 12, 3)) or "")

    from halal_trader.core.halt import set_halt

    await set_halt(engine, reason="a pause")
    assert await trouble(date(2026, 12, 3)) is None


async def test_each_agent_book_needs_one_usable_answer(engine: AsyncEngine) -> None:
    async def trouble(day: date, budget: float = 75.0) -> str:
        got = await data_alarm.agents(engine, day, budget_usd=budget)
        return got["answers:agents"].trouble or ""

    assert await trouble(WED) == ""  # no agent here
    await beat(engine, AGENT_PROCESS, {"enabled": True}, now=datetime.now(UTC))
    for book in ("agent", "agent-twin", "agent-2"):
        await _sat(engine, book, WED)
    assert await trouble(WED) == ""  # books that never sat are not missed

    thu = date(2026, 12, 3)
    await _sat(engine, "agent", thu)
    await _sat(engine, "agent", thu, "failed")
    await _sat(engine, "agent-twin", thu, "failed")
    assert ": agent-twin, agent-2." in await trouble(thu)

    # The copies' share of the month is spent: they stay away by design.
    async with engine.begin() as conn:
        await conn.execute(
            text(
                "INSERT INTO llm_spend (day, consumer, calls, spent_usd) VALUES (:d, 'agent', 1, 9)"
            ),
            {"d": thu},
        )
    said = await trouble(thu, budget=10.0)
    assert "agent-twin" in said and "agent-2" not in said


async def test_a_rule_that_cannot_be_read_leaves_its_alarm_open(
    engine: AsyncEngine, monkeypatch: pytest.MonkeyPatch
) -> None:
    tg = Telegram()
    await _good_day(engine, WED, news=0)
    thu = date(2026, 12, 3)
    assert len(await _pass(engine, tg, et(thu, 9))) == 1

    async def broken(*_: Any) -> Any:
        raise RuntimeError("no database")

    monkeypatch.setattr(data_alarm, "news", broken)
    assert await _pass(engine, tg, et(date(2026, 12, 3), 10)) == []
    assert (await read_beats(engine))[WATCHDOG].detail["data"] == {  # type: ignore[index]
        "news:fiscal.ai": "2026-12-03"
    }
