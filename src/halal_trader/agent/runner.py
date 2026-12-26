"""The agent's process: it keeps the agents' and twins' books through the trading day.

Every ``tick_seconds`` while the market is open, code settles orders, enforces
stops and looks at the watches of every book. At the set times, or when a watch
comes true, the model sits down with each. A session runs beside the ticks, so
stops are enforced while it thinks. The first pair goes first: the copies of it
wait for a free place, and stop while the month still holds money for the first.
Shortly before each set time EDGAR is read again for the names the books may touch, so
a filing of this morning is known to the session and to the watch that waits for it.

What ran is read from ``agent_sessions``, not remembered: a restart repeats
nothing and skips nothing. Without its own account's keys the process stays up
and does nothing, and says so in its heartbeat.
"""

from __future__ import annotations

import asyncio
import contextlib
import html
import logging
import signal
import time as clock
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from datetime import UTC, date, datetime, time, timedelta
from typing import Any, Final

from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncConnection, AsyncEngine, AsyncSession
from sqlmodel import col, select

from halal_trader.agent import briefing, kept, loop, worlds
from halal_trader.agent.act import Act
from halal_trader.agent.desk import Desk
from halal_trader.agent.look import Look
from halal_trader.agent.panel import Panel, load_panel, newest_bar_day
from halal_trader.agent.prompts import AGENT_PROMPT, AGENT_SYSTEM, TWIN_PROMPT, TWIN_SYSTEM
from halal_trader.agent.sim import SimBroker
from halal_trader.agent.toolbox import AgentTool
from halal_trader.compliance.sec import SecClient
from halal_trader.config import Settings
from halal_trader.core.heartbeat import AGENT_PROCESS, RESEARCH, beat, claim_once, read_beat
from halal_trader.core.llm import spend
from halal_trader.core.llm.claude import ClaudeLLM
from halal_trader.core.llm.factory import create_agent_llm
from halal_trader.data.alpaca_market import AlpacaMarketData
from halal_trader.db.models import AgentSession
from halal_trader.events.daily import FILINGS_AGAIN, filings_read, read_near_filings
from halal_trader.execution.alpaca_broker import AlpacaRestBroker
from halal_trader.foresight import nightly
from halal_trader.foresight.ledger import in_time
from halal_trader.market_hours import (
    MARKET_TZ,
    effective_close_time,
    is_market_open_local,
    is_trading_day,
    now_eastern,
)
from halal_trader.notifications.telegram import AlertSink, TelegramNotifier
from halal_trader.portfolio.core_account import AGENT, AGENT_PAIRS
from halal_trader.trading.protective_stops import ProtectedBroker

logger = logging.getLogger(__name__)

# pg advisory-lock key for "one agent per database" (ASCII 'HALALAGT').
_LOCK_KEY: Final = 0x48414C414C414754
BEAT_EVERY_S: Final = 60.0
LAST_START: Final = timedelta(minutes=10)  # before the close; later, a session cannot act
RETRY_AFTER: Final = timedelta(minutes=5)  # a slot whose session failed is tried once more
WAKE_GAP: Final = timedelta(minutes=15)  # between a session's end and a wake
TICKS_BEFORE_ALERT: Final = 4  # failures in a row
REHEARSAL: Final = "agent-rehearsal"
MAX_SITTING: Final = 4  # sessions at once, before a copy waits for its turn
# The copies stop at this share of the month's money: the rest is the first pair's.
COPIES_SHARE: Final = 0.85
QUOTE_FRESH_S: Final = 3.0
LOOK_FOR_BARS_EVERY_S: Final = 300.0
READ_FILINGS_BEFORE: Final = timedelta(minutes=15)  # a session; the reading takes 2 or 3
# The night waits for the evening run to finish, and goes ahead without it from here on.
NIGHT_AT_THE_LATEST: Final = time(4, 0)


def own_keys_problem(settings: Settings) -> str | None:
    """Why the agent may not run, or None. It must never share another's account."""
    agent = settings.agent
    if not agent.enabled:
        return "its Alpaca keys are not set"
    if agent.alpaca_api_key in (settings.alpaca.api_key, settings.core.alpaca_api_key):
        return "its Alpaca key is another strategy's"
    return None


@dataclass
class Seat:
    """One book and the model that sits at it."""

    desk: Desk
    llm: ClaudeLLM
    system: str
    prompt_version: str
    look: Look | None  # None: the twin, which is given a page instead
    world: int = 0  # the pair's share of the stocks (worlds.py); 0: all of them
    waiting: list[str] = field(default_factory=list)  # came true since it last sat
    task: asyncio.Task[Any] | None = None
    failures: int = 0

    @property
    def book(self) -> str:
        return self.desk.book

    @property
    def busy(self) -> bool:
        return self.task is not None and not self.task.done()


class Panels:
    """The newest panel, read again once a new day of bars is stored, or an evening's
    filings: the bars come minutes before them, and the results days are theirs."""

    def __init__(self, engine: AsyncEngine) -> None:
        self._engine = engine
        self._panel: Panel | None = None
        self._made_from: tuple[date | None, datetime | None] | None = None
        self._lock = asyncio.Lock()

    async def __call__(self) -> Panel:
        async with self._lock:
            stored = (
                await newest_bar_day(self._engine),
                await filings_read(self._engine, evening_only=True),
            )
            if self._panel is None or self._made_from != stored:
                self._panel = None  # two would not be needed, and each is 200 MB
                panel = await load_panel(self._engine)
                await asyncio.to_thread(panel.warm)
                self._panel, self._made_from = panel, stored
            return self._panel


class Quotes:
    """Snapshots for the simulated books, asked once for the several readings of
    one pass: nine books asking each time would near Alpaca's limit per minute."""

    def __init__(self, source: Callable[[str], Awaitable[Any]]) -> None:
        self._source = source
        self._kept: dict[str, tuple[float, Any]] = {}

    async def __call__(self, symbols: str) -> Any:
        now = clock.monotonic()
        self._kept = {k: v for k, v in self._kept.items() if now - v[0] < QUOTE_FRESH_S}
        if symbols not in self._kept:
            self._kept[symbols] = (now, await self._source(symbols))
        return self._kept[symbols][1]


async def sit(
    engine: AsyncEngine, seat: Seat, panels: Panels, settings: Settings, *, kind: str, trigger: str
) -> AgentSession:
    """One session from its page to its end; a failure is the row's status."""
    row = await loop.open_session(
        engine,
        book=seat.book,
        kind=kind,
        trigger=trigger,
        model=seat.llm.model,
        prompt_version=seat.prompt_version,
    )
    assert row.id is not None
    try:
        panel = worlds.seen(await panels(), seat.world)
        row.equity = (await seat.desk.state()).equity
        page = await briefing.write(seat.desk, panel, why=_why(kind, trigger))
        if seat.look is None:
            page += "\n\n" + briefing.page(panel, await briefing.on_its_mind(seat.desk))
    except Exception as exc:  # noqa: BLE001 -- recorded as the session's failure
        return await loop.fail(engine, row, exc)
    kept.keep(
        settings.resolve_data_dir(),
        "agent",
        f"session-{row.id}-{seat.book}",
        row.day,
        system=seat.system,
        page=page,
    )
    tools: list[AgentTool] = [
        *(seat.look.tools() if seat.look else []),
        *Act(seat.desk, row.id, world=seat.world).tools(),
    ]
    return await loop.run(
        engine,
        seat.llm,
        row,
        system=seat.system,
        briefing=page,
        tools=tools,
        max_turns=settings.agent.max_turns,
        usd_cap=settings.agent.session_usd_cap,
    )


def _why(kind: str, trigger: str) -> str:
    if kind == "wake":
        return f"something you asked to be woken for happened: {trigger}"
    return f"it is your {trigger} session"


def _sits(now: datetime, slot: str) -> datetime:
    """When the session set for ``slot`` starts today."""
    return datetime.combine(now.date(), time.fromisoformat(slot), now.tzinfo)


class Runner:
    def __init__(self, engine: AsyncEngine, settings: Settings) -> None:
        self._engine = engine
        self._settings = settings
        self._limits = settings.agent
        self._notifier = TelegramNotifier(settings.telegram.bot_token, settings.telegram.chat_id)
        self._alerts = AlertSink(self._notifier)
        self._meter = spend.SpendMeter(
            engine,
            consumer="agent",
            cap_usd=0.0,  # each session has its own cap; the month's holds them all
            enforce=True,
            alert=self._alerts.notify,
            monthly_cap_usd=spend.monthly_cap_for("agent", settings.llm),
        )
        keys = (self._limits.alpaca_api_key, self._limits.alpaca_secret_key)
        self._account = AlpacaRestBroker(*keys, paper=True)
        self._market = AlpacaMarketData(*keys, paper=True)
        user_agent = settings.edgar.user_agent
        self._sec = SecClient(user_agent) if "@" in user_agent else None
        self._panels = Panels(engine)
        self._agent = Seat(
            Desk(
                engine,
                AGENT,
                ProtectedBroker(self._account),
                self._limits,
                tell=self._tell,
                splits=self._market.splits,
            ),
            create_agent_llm(settings),
            AGENT_SYSTEM,
            AGENT_PROMPT.version_id,
            self._arms(AGENT),
        )
        # The twin, then the copies of both: their money is the agent's on its first day.
        self._simulated: list[Seat] = []
        self._quotes = Quotes(self._account.get_stock_snapshot)
        self._night: asyncio.Task[None] | None = None
        self._filings: asyncio.Task[None] | None = None
        self._filings_for: datetime | None = None  # the session they were last read for
        self._looked_for_bars = -LOOK_FOR_BARS_EVERY_S
        self._stop = asyncio.Event()

    def _arms(self, book: str, world: int = 0) -> Look:
        async def panel() -> Panel:
            return worlds.seen(await self._panels(), world)

        return Look(
            self._engine,
            panel,
            snapshots=self._account.get_stock_snapshot,
            news=self._market,
            filings=self._sec,
            book=book,
        )

    # ── the process ───────────────────────────────────────────────

    async def run(self) -> None:
        running = asyncio.get_running_loop()
        for sig in (signal.SIGTERM, signal.SIGINT):
            with contextlib.suppress(NotImplementedError, RuntimeError):
                running.add_signal_handler(sig, self._stop.set)
        lock = await _take_lock(self._engine)
        beats: asyncio.Task[None] | None = None
        spend.install(self._meter)
        try:
            await self._account.connect()
            # Only now: a process that dies here at every start must look dead.
            beats = asyncio.create_task(self._beat())
            await self._close_interrupted()
            while not self._stop.is_set():
                if not await _holds_lock(lock):
                    raise RuntimeError("the agent's database lock was lost; docker restarts it")
                await self.step()
                await self._maybe_foresee()
                with contextlib.suppress(TimeoutError):
                    await asyncio.wait_for(self._stop.wait(), self._limits.tick_seconds)
        except Exception as exc:
            # The alert cooldown dies with the process; the claim is in the database.
            with contextlib.suppress(Exception):
                if await claim_once(self._engine, f"agent.crashed:{now_eastern().date()}"):
                    await self._alerts.notify("agent.crashed", f"the agent stopped: {exc!r}")
            raise
        finally:
            tasks = [
                t for t in (beats, self._night, self._filings, *(s.task for s in self._seats)) if t
            ]
            for task in tasks:
                task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
            for closing in (
                self._account.disconnect(),
                self._market.aclose(),
                self._notifier.close(),
                *([self._sec.aclose()] if self._sec else []),
            ):
                with contextlib.suppress(Exception):
                    await closing
            with contextlib.suppress(Exception):
                await lock.invalidate()  # ends the database session, and the lock with it

    async def _beat(self) -> None:
        while True:
            busy = [s.book for s in self._seats if s.busy]
            await beat(self._engine, AGENT_PROCESS, {"enabled": True, "in_session": busy})
            await asyncio.sleep(BEAT_EVERY_S)

    @property
    def _seats(self) -> list[Seat]:
        return [self._agent, *self._simulated]

    async def _close_interrupted(self) -> None:
        """Sessions a restart cut off. Their orders are the desk's to settle."""
        async with self._engine.begin() as conn:
            await conn.execute(
                text(
                    "UPDATE agent_sessions SET status = 'failed', finished_at = now(), "
                    "error = 'interrupted by a restart' WHERE status = 'running'"
                )
            )

    # ── one pass ──────────────────────────────────────────────────

    async def step(self) -> None:
        now = now_eastern()
        if not is_trading_day(now.date()):
            return
        close = datetime.combine(now.date(), effective_close_time(now.date()), now.tzinfo)
        if is_market_open_local():
            await self._seat_the_simulated()
            self._maybe_read_filings(now)
            for seat in self._seats:
                await self._tick(seat)
                await self._maybe_sit(seat, now, close)
        elif close < now < close + timedelta(hours=3) and not any(s.busy for s in self._seats):
            await self._end_day(now)

    def _maybe_read_filings(self, now: datetime) -> None:
        """Once before each set time, beside the ticks; a session never waits for it."""
        if self._sec is None or (self._filings is not None and not self._filings.done()):
            return
        for slot in self._limits.session_times:
            sits = _sits(now, slot)
            if sits - READ_FILINGS_BEFORE <= now < sits and self._filings_for != sits:
                self._filings_for = sits
                self._filings = asyncio.create_task(self._read_filings(now.date()))
                return

    async def _read_filings(self, day: date) -> None:
        try:
            n = await read_near_filings(self._engine, self._sec, today=day, task=FILINGS_AGAIN)
            logger.info("agent: %d new filings before the session", n)
        except Exception as exc:  # the page says when they were last read
            logger.exception("agent: the filings were not read before the session")
            await self._alerts.notify("agent.filings_failed", f"before a session: {exc!r}")

    async def _seat_the_simulated(self) -> None:
        """Once the agent's book has opened its first day, with the same money."""
        if self._simulated:
            return
        try:
            await self._agent.desk.state()  # opens the agent's day
            async with self._engine.connect() as conn:
                start = (
                    await conn.execute(
                        text(
                            "SELECT starting_equity FROM daily_pnl WHERE account = :a "
                            "ORDER BY date LIMIT 1"
                        ),
                        {"a": AGENT},
                    )
                ).scalar()
        except Exception as exc:  # noqa: BLE001 -- tried again next pass
            logger.warning("the simulated books could not be opened yet: %r", exc)
            return
        if not start:
            return
        self._simulated = [
            self._simulated_seat(book, float(start), arms=book == with_tools, world=world)
            for world, (with_tools, without) in enumerate(AGENT_PAIRS)
            for book in (with_tools, without)
            if book != AGENT
        ]

    def _simulated_seat(self, book: str, start_equity: float, *, arms: bool, world: int) -> Seat:
        broker = SimBroker(self._engine, book, self._quotes, start_equity=start_equity)
        return Seat(
            Desk(self._engine, book, broker, self._limits, splits=self._market.splits),
            create_agent_llm(self._settings),
            AGENT_SYSTEM if arms else TWIN_SYSTEM,
            (AGENT_PROMPT if arms else TWIN_PROMPT).version_id,
            self._arms(book, world) if arms else None,
            world,
        )

    async def _tick(self, seat: Seat) -> None:
        try:
            await seat.desk.tick()
            for w in await seat.desk.due_watches():
                seat.waiting.append(await seat.desk.what_happened(w))
            seat.failures = 0
        except Exception as exc:
            seat.failures += 1
            logger.exception("%s: tick failed (%d in a row)", seat.book, seat.failures)
            if seat.failures >= TICKS_BEFORE_ALERT:
                await self._alerts.notify(
                    "agent.tick_failed",
                    f"{seat.book}: {seat.failures} passes in a row failed ({exc!r}). Stops "
                    "already resting at Alpaca still hold.",
                )

    async def _maybe_sit(self, seat: Seat, now: datetime, close: datetime) -> None:
        if seat.busy or now >= close - LAST_START:
            return
        try:
            due = await self._due(seat, now)
            if due is None:
                return
            await self._meter.check()
            if seat.book not in AGENT_PAIRS[0] and not await self._copies_may_sit():
                return
        except spend.BudgetExhausted:
            return  # the meter has alerted
        except Exception as exc:  # noqa: BLE001 -- tried again next pass
            logger.warning("%s: could not tell what is due: %r", seat.book, exc)
            return
        kind, trigger = due
        seat.waiting.clear()
        logger.info("%s: sitting down (%s: %s)", seat.book, kind, trigger)
        seat.task = asyncio.create_task(self._sit(seat, kind, trigger))

    async def _copies_may_sit(self) -> bool:
        if sum(s.busy for s in self._seats) >= MAX_SITTING:
            return False
        spent = float(await self._meter.spent_this_month())
        return spent < COPIES_SHARE * self._settings.llm.monthly_agent_usd

    async def _sit(self, seat: Seat, kind: str, trigger: str) -> None:
        row = await sit(
            self._engine, seat, self._panels, self._settings, kind=kind, trigger=trigger
        )
        logger.info(
            "%s: session %s %s after %d turns, $%.2f",
            seat.book,
            row.id,
            row.status,
            row.turns,
            row.cost_usd,
        )
        if row.status == "failed":
            await self._alerts.notify(
                "agent.session_failed", f"{seat.book} session {row.id} ({trigger}): {row.error}"
            )

    async def _due(self, seat: Seat, now: datetime) -> tuple[str, str] | None:
        async with AsyncSession(self._engine) as session:
            today = list(
                (
                    await session.execute(
                        select(AgentSession)
                        .where(AgentSession.book == seat.book)
                        .where(AgentSession.day == now.date())
                        .order_by(col(AgentSession.started_at))
                    )
                ).scalars()
            )
        # Only the latest slot: after a late start, one session covers both.
        slots = [s for s in self._limits.session_times if time.fromisoformat(s) <= now.time()]
        if slots:
            tries = [r for r in today if r.kind == "scheduled" and r.trigger == max(slots)]
            again = (
                len(tries) == 1
                and tries[0].status == "failed"
                and now - tries[0].started_at >= RETRY_AFTER
            )
            if not tries or again:
                return "scheduled", max(slots)
        if not seat.waiting:
            return None
        # The session about to start is told of it on its page: one sitting, not two.
        if any(
            now < _sits(now, s) <= now + READ_FILINGS_BEFORE for s in self._limits.session_times
        ):
            return None
        ended = [r.finished_at for r in today if r.finished_at]
        if ended and now - max(ended) < WAKE_GAP:
            return None
        woken = sum(r.kind == "wake" for r in today)
        if woken >= self._limits.max_wakes_per_day or not await self._can_afford_a_wake(now):
            seat.waiting.clear()  # the next session's page says it happened
            return None
        return "wake", "; ".join(seat.waiting)[:500]

    async def _can_afford_a_wake(self, now: datetime) -> bool:
        """Wakes must not eat the month's scheduled sessions: only while on pace."""
        day = now.astimezone(UTC)
        days = (day.replace(day=28) + timedelta(days=4)).replace(day=1) - timedelta(days=1)
        pace = self._settings.llm.monthly_agent_usd * day.day / days.day
        spent = float(await self._meter.spent_this_month())
        return spent <= pace + 2 * self._limits.session_usd_cap

    # ── the end of the day, and what the operator is told ─────────

    async def _end_day(self, now: datetime) -> None:
        await self._seat_the_simulated()
        lines = []
        today: dict[str, float] = {}
        for seat in self._seats:
            try:
                if await seat.desk.day_is_closed():
                    continue
                state = await seat.desk.state()  # opens a day this process slept through
                await seat.desk.end_day()
                held = ", ".join(h.symbol for h in state.held) or "nothing"
                today[seat.book] = state.day_change
                if seat.book not in AGENT_PAIRS[0]:
                    continue
                lines.append(
                    f"{seat.book}: ${state.equity:,.2f} ({100 * state.day_change:+.2f}% today), "
                    f"holds {held}"
                )
            except Exception as exc:
                logger.exception("%s: the day was not closed", seat.book)
                await self._alerts.notify("agent.end_day_failed", f"{seat.book}: {exc!r}")
        if copies := [p for p in AGENT_PAIRS[1:] if today.keys() >= set(p)]:
            agents, twins = (
                100 * sum(today[p[side]] for p in copies) / len(copies) for side in (0, 1)
            )
            lines.append(
                f"{len(copies)} more pairs, on average today: agents {agents:+.2f}%, "
                f"twins {twins:+.2f}%"
            )
        if lines and await claim_once(self._engine, f"agent.day:{now.date().isoformat()}"):
            await self._notifier.send(
                "<b>The agent's day</b> (paper)\n" + html.escape("\n".join(lines))
            )

    # ── the night ─────────────────────────────────────────────────

    async def _maybe_foresee(self) -> None:
        """Once the evening run is over, and never while the market is open: the foresight
        work (foresight/nightly.py) runs beside the loop, one try a night."""
        if self._night is not None and not self._night.done():
            return
        now = clock.monotonic()
        if now - self._looked_for_bars < LOOK_FOR_BARS_EVERY_S or is_market_open_local():
            return
        self._looked_for_bars = now
        try:
            day = await newest_bar_day(self._engine)
            # Between the close and the day's bars, the newest day is yesterday's: too late
            # to forecast from, and not to be used up.
            if day is None or not in_time(day) or await nightly.already_done(self._engine, day):
                return
            finished = await self._evening_run_finished(day)
            if not finished and now_eastern() < datetime.combine(
                day + timedelta(days=1), NIGHT_AT_THE_LATEST, MARKET_TZ
            ):
                return
            if not await claim_once(self._engine, f"foresight:{day.isoformat()}"):
                return
        except Exception as exc:  # noqa: BLE001 -- looked for again in five minutes
            logger.warning("foresight: could not tell what is due: %r", exc)
            return
        self._night = asyncio.create_task(self._foresee(finished))

    async def _evening_run_finished(self, day: date) -> bool:
        """Has the bot's evening run (bars, then the screen, then news and filings) finished
        for ``day``? The bars come first, minutes before that day's news and filings."""
        last = await read_beat(self._engine, RESEARCH)
        closed = datetime.combine(day, effective_close_time(day), MARKET_TZ)
        return last is not None and last.beat_at > closed

    async def _foresee(self, evening_finished: bool) -> None:
        try:
            done = await nightly.run(
                self._engine,
                self._settings,
                await self._panels(),
                evening_finished=evening_finished,
            )
        except Exception as exc:
            logger.exception("foresight: the night's work failed")
            await self._alerts.notify("foresight.failed", f"the night's work failed: {exc!r}")
            return
        await self._notifier.send(
            f"<b>Foresight</b> (paper), {done.day}\n{html.escape(done.line()[:900])}",
            silent=True,
        )

    async def _tell(self, kind: str, message: str) -> None:
        if kind in ("agent.buy", "agent.sell"):  # never held back by the alert cooldown
            await self._notifier.send(f"<b>Agent</b> (paper): {html.escape(message[:900])}")
        else:
            await self._alerts.notify(kind, message)


# ── one agent per database ────────────────────────────────────────


async def _take_lock(engine: AsyncEngine) -> AsyncConnection:
    """A session-level advisory lock for the life of the process (AUTOCOMMIT: an
    open transaction would hold back vacuum; see TradingBot._acquire_trading_lock)."""
    conn = await (await engine.connect()).execution_options(isolation_level="AUTOCOMMIT")
    got = (await conn.execute(text("SELECT pg_try_advisory_lock(:k)"), {"k": _LOCK_KEY})).scalar()
    if not got:
        await conn.close()
        raise RuntimeError("another agent holds the lock on this database")
    return conn


async def _holds_lock(conn: AsyncConnection) -> bool:
    try:
        return bool(
            (
                await conn.execute(
                    text(
                        "SELECT EXISTS (SELECT 1 FROM pg_locks WHERE locktype = 'advisory' "
                        "AND granted AND pid = pg_backend_pid() "
                        "AND ((classid::bigint << 32) | objid::bigint) = :k)"
                    ),
                    {"k": _LOCK_KEY},
                )
            ).scalar()
        )
    except Exception as exc:  # noqa: BLE001 -- any failure means not proven held
        logger.warning("agent lock check failed: %r", exc)
        return False


# ── entry points ──────────────────────────────────────────────────


async def serve(engine: AsyncEngine, settings: Settings) -> None:
    """The container's command."""
    if problem := own_keys_problem(settings):
        logger.warning("the agent is off: %s", problem)
        stop = asyncio.Event()
        running = asyncio.get_running_loop()
        for sig in (signal.SIGTERM, signal.SIGINT):
            with contextlib.suppress(NotImplementedError, RuntimeError):
                running.add_signal_handler(sig, stop.set)
        while not stop.is_set():
            await beat(engine, AGENT_PROCESS, {"enabled": False, "why": problem})
            with contextlib.suppress(TimeoutError):
                await asyncio.wait_for(stop.wait(), BEAT_EVERY_S)
        return
    await Runner(engine, settings).run()


async def rehearse(
    engine: AsyncEngine, settings: Settings, *, twin: bool = False, equity: float = 100_000.0
) -> AgentSession:
    """One session on a book of its own with simulated fills, at any hour. It
    calls the model and spends from the agent's monthly pool; it sends no order."""
    meter = spend.SpendMeter(
        engine,
        consumer="agent",
        cap_usd=0.0,
        enforce=True,
        monthly_cap_usd=spend.monthly_cap_for("agent", settings.llm),
    )
    keys = settings.agent if settings.agent.enabled else None
    key, secret = (
        (keys.alpaca_api_key, keys.alpaca_secret_key)
        if keys
        else (settings.alpaca.api_key, settings.alpaca.secret_key)
    )
    quotes = AlpacaRestBroker(key, secret)
    market = AlpacaMarketData(key, secret)
    user_agent = settings.edgar.user_agent
    sec = SecClient(user_agent) if "@" in user_agent else None
    panels = Panels(engine)
    broker = SimBroker(engine, REHEARSAL, quotes.get_stock_snapshot, start_equity=equity)
    seat = Seat(
        Desk(engine, REHEARSAL, broker, settings.agent, is_open=lambda: True),
        create_agent_llm(settings),
        TWIN_SYSTEM if twin else AGENT_SYSTEM,
        (TWIN_PROMPT if twin else AGENT_PROMPT).version_id,
        None
        if twin
        else Look(
            engine,
            panels,
            snapshots=quotes.get_stock_snapshot,
            news=market,
            filings=sec,
            book=REHEARSAL,
        ),
    )
    try:
        with spend.metered(meter):
            return await sit(
                engine,
                seat,
                panels,
                settings,
                kind="manual",  # the model is not told: it would act differently
                trigger=settings.agent.session_times[0],
            )
    finally:
        await quotes.disconnect()
        await market.aclose()
        if sec is not None:
            await sec.aclose()
