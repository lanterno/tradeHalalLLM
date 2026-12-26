"""The market's large answers are made before anybody asks (web/ready.py)."""

from __future__ import annotations

import asyncio
from types import SimpleNamespace
from typing import Any

import pytest

from halal_trader.find.table import NoTable
from halal_trader.web import ready
from halal_trader.web.ready import Kept

CTX: Any = SimpleNamespace()


class Clock:
    def __init__(self, monkeypatch: pytest.MonkeyPatch) -> None:
        self.now = 1000.0
        monkeypatch.setattr(ready, "time", SimpleNamespace(monotonic=lambda: self.now))


@pytest.fixture
def clock(monkeypatch) -> Clock:
    return Clock(monkeypatch)


class Maker:
    """Counts what it makes; ``hold`` keeps it at work, ``fails`` breaks it."""

    def __init__(self) -> None:
        self.made = 0
        self.fails: Exception | None = None
        self.hold: asyncio.Event | None = None

    async def __call__(self, _: Any) -> dict[str, Any]:
        self.made += 1
        n = self.made
        if self.hold is not None:
            await self.hold.wait()
        if self.fails is not None:
            raise self.fails
        return {"n": n}


async def test_two_readers_an_hour_apart_share_one_answer(clock: Clock) -> None:
    make = Maker()
    kept = Kept("find", make, unread="not read")
    assert await kept.get(CTX) == {"n": 1}
    clock.now += 3600
    assert await kept.get(CTX) == {"n": 1}
    clock.now += 3601  # over two hours old
    assert await kept.get(CTX) == {"n": 2}


async def test_a_star_is_answered_on_the_spot(clock: Clock) -> None:
    stars = [0]
    kept = Kept("find", Maker(), unread="not read", version=lambda _: stars[0])
    await kept.get(CTX)
    assert not kept.outdated(CTX)
    stars[0] = 1
    assert kept.outdated(CTX)
    assert await kept.get(CTX) == {"n": 2}


async def test_a_reader_during_a_remake_gets_the_last_answer_at_once(clock: Clock) -> None:
    make = Maker()
    kept = Kept("closes", make, unread="not read")
    await kept.get(CTX)
    make.hold = asyncio.Event()
    remaking = asyncio.create_task(kept.remake(CTX))
    await asyncio.sleep(0)
    assert make.made == 2
    assert await asyncio.wait_for(kept.get(CTX), 0.5) == {"n": 1}
    make.hold.set()
    await remaking
    assert await kept.get(CTX) == {"n": 2} and make.made == 2


async def test_the_first_reader_waits_for_the_one_being_made(clock: Clock) -> None:
    make = Maker()
    make.hold = asyncio.Event()
    kept = Kept("closes", make, unread="not read")
    making = asyncio.create_task(kept.remake(CTX))
    await asyncio.sleep(0)
    reader = asyncio.create_task(kept.get(CTX))
    await asyncio.sleep(0)
    make.hold.set()
    await making
    assert await reader == {"n": 1} and make.made == 1


async def test_a_remake_overtaken_by_a_star_is_not_kept(clock: Clock) -> None:
    make, stars = Maker(), [0]
    kept = Kept("find", make, unread="not read", version=lambda _: stars[0])
    await kept.get(CTX)
    make.hold = asyncio.Event()
    remaking = asyncio.create_task(kept.remake(CTX))
    await asyncio.sleep(0)
    stars[0] = 1
    make.hold.set()
    await remaking
    assert await kept.get(CTX) == {"n": 3}


async def test_a_failure_leaves_the_last_answer(clock: Clock) -> None:
    make = Maker()
    make.fails = RuntimeError("down")
    kept = Kept("closes", make, unread="not read")
    assert await kept.get(CTX) == {"unavailable": "not read"}
    make.fails = None
    good = await kept.get(CTX)
    make.fails = RuntimeError("down")
    clock.now += 7201
    assert await kept.get(CTX) == good
    make.fails = NoTable("no halal screen is on file")
    assert await kept.get(CTX) == {"unavailable": "no halal screen is on file"}


async def test_an_answer_with_a_part_missing_does_not_last(clock: Clock) -> None:
    splits: list[Any] = [None, None, []]

    async def make(_: Any) -> dict[str, Any]:
        return {"splits": splits.pop(0)}

    kept = Kept("closes", make, unread="", whole=lambda a: a["splits"] is not None)
    assert not kept.partial()
    await kept.get(CTX)
    assert kept.partial()  # so the background makes it again at its next look
    clock.now += 299
    await kept.get(CTX)
    assert len(splits) == 2
    clock.now += 1
    await kept.get(CTX)
    assert len(splits) == 1 and kept.partial()
    await kept.remake(CTX)
    assert not kept.partial()
    clock.now += 3600
    assert await kept.get(CTX) == {"splits": []}


class _Stop(BaseException):
    """Ends ``keep_ready`` where the test has seen enough."""


async def test_the_background_makes_what_changed_and_retries_what_failed(
    clock: Clock, monkeypatch
) -> None:
    stars, stamp = [0], ["monday"]
    makes = {n: Maker() for n in ("names", "find", "board")}
    records: list[bool] = []

    async def record(_: Any) -> dict[str, Any]:
        records.append(bool(records))  # a part is missing the first time
        return {"whole": records[-1]}

    answers = [
        Kept("record", record, unread="", whole=lambda a: bool(a["whole"])),
        Kept("names", makes["names"], unread=""),
        Kept("find", makes["find"], unread="", version=lambda _: stars[0]),
        Kept("board", makes["board"], unread="", lasts=lambda _: 300),
    ]
    seen: list[tuple[int, ...]] = []

    def star() -> None:
        stars[0] += 1

    def screen() -> None:
        stamp[0] = "tuesday"
        makes["names"].fails = RuntimeError("down")

    def mended() -> None:
        makes["names"].fails = None

    def hour() -> None:
        clock.now += 3600

    steps = iter([star, screen, mended, lambda: None, hour])

    async def made_from(_: Any) -> tuple[object, ...]:
        return (stamp[0],)

    async def sleep(seconds: float) -> None:
        if seconds == ready.START_S:
            return
        seen.append(tuple(m.made for m in makes.values()))
        clock.now += 60
        step = next(steps, None)
        if step is None:
            raise _Stop
        step()

    monkeypatch.setattr(ready, "made_from", made_from)
    monkeypatch.setattr(ready, "asyncio", SimpleNamespace(sleep=sleep, Lock=asyncio.Lock))
    with pytest.raises(_Stop):
        await ready.keep_ready(CTX, answers)
    assert seen == [
        (1, 1, 1),  # at startup
        (1, 2, 1),  # a star: only what rests on it, not the board, though five minutes pass
        (2, 3, 2),  # a new screen: all, and the names fail
        (3, 3, 2),  # they are tried again
        (3, 3, 2),  # nothing changed
        (4, 4, 3),  # an hour
    ]
    assert len(records) == 4  # at startup, a minute later for its part, the screen, the hour


async def test_what_the_answers_are_made_from(engine, tmp_path) -> None:
    from sqlalchemy import text

    settings = SimpleNamespace(resolve_data_dir=lambda: tmp_path)
    ctx: Any = SimpleNamespace(engine=engine, settings=settings)
    before = await ready.made_from(ctx)
    assert before == await ready.made_from(ctx)
    async with engine.begin() as conn:
        await conn.execute(
            text(
                "INSERT INTO halal_screen_results (as_of, symbol, sic_description, verdict, "
                "reasons, metrics, method, screened_at) VALUES ('2026-12-21', 'AAA', 'S', "
                "'halal', '[]', '{}', 't', now())"
            )
        )
    screened = await ready.made_from(ctx)
    assert screened != before
    from halal_trader.core import heartbeat as hb

    await hb.beat(engine, hb.RESEARCH)
    assert await ready.made_from(ctx) != screened
