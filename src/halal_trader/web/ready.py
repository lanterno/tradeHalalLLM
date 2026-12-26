"""The market's large answers, made before anybody asks.

Find, its record, the names, the closes and the board take one to six seconds to make,
and a phone opened after a quiet hour used to wait for each. ``keep_ready`` runs beside
the web and makes them again when what they are made from changes (a new day, a new
screen, the evening run finished, an evening kept), and at least once an hour, one after
another. A reader is given the kept answer at once; only one who changed a star or a
lens, or comes to a board in session older than five minutes, waits for a new one. An
answer with a part that could not be read is made again a minute later.
"""

from __future__ import annotations

import asyncio
import logging
import time
from collections.abc import Awaitable, Callable
from datetime import date, datetime
from typing import Any, Final

from sqlalchemy import text

from halal_trader.core.context import DashboardContext

logger = logging.getLogger(__name__)

LASTS_S: Final = 7200  # an answer older than this is made again for whoever asks
EVERY_S: Final = 3600  # and the background makes each again at least this often
LOOK_S: Final = 60
PART_S: Final = 300  # what an answer with a part missing lasts, should nobody remake it
START_S: Final = 5  # the process answers its first requests before it starts

Answer = dict[str, Any]


class Kept:
    """One answer every reader shares."""

    def __init__(
        self,
        name: str,
        make: Callable[[DashboardContext], Awaitable[Answer]],
        *,
        unread: str,
        version: Callable[[DashboardContext], object] = lambda _: None,
        lasts: Callable[[Answer], float] = lambda _: LASTS_S,
        whole: Callable[[Answer], bool] = lambda _: True,
    ) -> None:
        """``version`` changes when a kept answer no longer holds; ``lasts``: for how many
        seconds one does; ``whole``: whether every part of one was read; ``unread``: what
        is said when none could ever be made."""
        self.name = name
        self._make = make
        self._unread = unread
        self._version = version
        self._lasts = lasts
        self._whole = whole
        self._lock = asyncio.Lock()
        self._last: tuple[float, object, Answer] | None = None

    def _current(self, version: object) -> Answer | None:
        if self._last is None:
            return None
        at, made_for, value = self._last
        lasts = self._lasts(value) if self._whole(value) else min(PART_S, self._lasts(value))
        return value if made_for == version and time.monotonic() - at < lasts else None

    def partial(self) -> bool:
        """The kept answer has a part that could not be read."""
        return self._last is not None and not self._whole(self._last[2])

    def outdated(self, ctx: DashboardContext) -> bool:
        """Kept for another version than now's."""
        return self._last is not None and self._last[1] != self._version(ctx)

    async def get(self, ctx: DashboardContext) -> Answer:
        from halal_trader.find.table import NoTable

        if (value := self._current(self._version(ctx))) is not None:
            return value
        async with self._lock:
            version = self._version(ctx)
            if (value := self._current(version)) is not None:
                return value
            try:
                value = await self._make(ctx)
            except NoTable as exc:
                return {"unavailable": str(exc)}
            except Exception as exc:  # noqa: BLE001 -- the last good answer stands in
                logger.warning("%s not made: %r", self.name, exc)
                return self._last[2] if self._last is not None else {"unavailable": self._unread}
            self._last = (time.monotonic(), version, value)
            return value

    async def remake(self, ctx: DashboardContext) -> None:
        """Make it anew while readers go on with the last one. Only when there is none to
        give do they wait for this one, rather than make a second beside it."""
        version = self._version(ctx)
        if self._current(version) is None:
            async with self._lock:
                value = await self._make(ctx)
        else:
            value = await self._make(ctx)
        if version == self._version(ctx):  # else a star or a lens changed meanwhile
            self._last = (time.monotonic(), version, value)


async def made_from(ctx: DashboardContext) -> tuple[object, ...]:
    """Changes when the answers would: cheap enough to look at every minute."""
    from halal_trader.core import heartbeat as hb
    from halal_trader.find.shelf import Shelf
    from halal_trader.market_hours import today_eastern

    async with ctx.engine.connect() as conn:
        screened: datetime | None = (
            await conn.execute(
                text(
                    "SELECT max(screened_at) FROM halal_screen_results "
                    "WHERE as_of = (SELECT max(as_of) FROM halal_screen_results)"
                )
            )
        ).scalar()
    evening = await hb.read_beat(ctx.engine, hb.RESEARCH)
    kept: list[date] = Shelf(ctx.settings.resolve_data_dir()).kept_days()
    return today_eastern(), screened, evening and evening.beat_at, kept[-1:]


async def keep_ready(ctx: DashboardContext, answers: list[Kept]) -> None:
    """Forever: make each of ``answers`` again when it is due, in their order."""
    from halal_trader.find.table import NoTable

    seen: tuple[object, ...] | None = None
    began = 0.0
    due: set[str] = set()
    await asyncio.sleep(START_S)
    while True:
        try:
            now = await made_from(ctx)
            if now != seen or time.monotonic() - began >= EVERY_S:
                seen, began = now, time.monotonic()
                due = {k.name for k in answers}
        except Exception as exc:  # noqa: BLE001 -- looked at again in a minute
            logger.warning("ready: not looked at: %r", exc)
        for kept in answers:
            if kept.name not in due and not kept.outdated(ctx) and not kept.partial():
                continue
            try:
                await kept.remake(ctx)
                due.discard(kept.name)
            except NoTable as exc:  # nothing to make it from; a new screen makes it due
                logger.debug("ready: no %s: %s", kept.name, exc)
                due.discard(kept.name)
            except Exception as exc:  # noqa: BLE001 -- the last one stands; tried again
                logger.warning("ready: %s not made: %r", kept.name, exc)
        await asyncio.sleep(LOOK_S)
