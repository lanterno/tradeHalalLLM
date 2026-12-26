"""Did the data come, and did the bots get answers? The watchdog's second question.

``core/heartbeat.py`` says whether a job ran. A job can run every evening and bring
nothing: the news lost its publisher on 17 November 2026 and the day trader's model
refused every call for 24 whole sessions, both under green heartbeats. So this reads the
stored rows of the last session and asks of them:

* **news**: did each publisher in :data:`COUNTED_ON` bring at least its floor of articles,
  and did any of them reach the live feed while the market was open? The evening run
  fetches the whole day again, so the first alone hides a feed that was dead all session.
* **filings**: were the halal, held and watched companies' SEC filings read after the close?
* **answers**: did the day trader, and each of the agent's books, get one usable answer?

A session is judged from :data:`JUDGED_AFTER` the next morning, when the evening run has
had its time; weekends and holidays are never judged. While a verdict is bad the message
goes out again each day, holidays too, and only a good verdict ends it. A session that is
excused (the kill-switch was on, the copies' budget was spent) says nothing either way: an
open alarm stays open and quiet. The floors are
fixed on purpose: an average of recent days learns the fault and falls silent.
"""

from __future__ import annotations

import html
import logging
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from datetime import UTC, date, datetime, timedelta
from typing import Final, Protocol

from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncEngine

from halal_trader.core.halt import is_halted
from halal_trader.core.heartbeat import AGENT_PROCESS, read_beat
from halal_trader.events.daily import filings_read
from halal_trader.events.publishers import FISCAL
from halal_trader.market_hours import (
    MARKET_CLOSE,
    MARKET_OPEN,
    MARKET_TZ,
    effective_close_time,
    last_close,
    previous_trading_day,
    trading_day_end_utc,
    trading_day_start_utc,
)
from halal_trader.notifications.telegram import AlertSink
from halal_trader.portfolio.core_account import AGENT_BOOKS, AGENT_PAIRS

logger = logging.getLogger(__name__)

JUDGED_AFTER: Final = timedelta(hours=2)  # past New York's midnight


@dataclass(frozen=True, slots=True)
class Publisher:
    """A news publisher we count on, and the fewest articles its day may bring."""

    name: str
    floor: int
    quiet_floor: int  # on a half day, and from 24 to 31 December


# A publisher leaves this list only by a decision written here, never by going quiet.
# Replayed over the stored sessions: fiscal.ai's lowest are 373 and, quiet, 196 (since 20
# October 2026). Benzinga under the same floors: one false ring from 2022 to its end (166
# articles on 23 December 2022), then every session from 16 November 2026.
COUNTED_ON: Final = (Publisher(FISCAL, floor=200, quiet_floor=100),)


@dataclass(frozen=True, slots=True)
class Verdict:
    title: str
    trouble: str | None = None  # None: all is well, unless excused
    excused: bool = False  # nothing was asked of that session, so it proves nothing


class Sender(Protocol):
    async def send(self, message: str) -> bool: ...


def morning_of(now: datetime) -> date:
    """The day ``now`` belongs to, which starts at :data:`JUDGED_AFTER` in New York."""
    return (now.astimezone(MARKET_TZ).replace(tzinfo=None) - JUDGED_AFTER).date()


def _quiet(day: date) -> bool:
    return effective_close_time(day) < MARKET_CLOSE or (day.month == 12 and 24 <= day.day <= 31)


async def news(
    engine: AsyncEngine, day: date, publishers: tuple[Publisher, ...] = COUNTED_ON
) -> dict[str, Verdict]:
    async with engine.connect() as conn:
        rows = await conn.execute(
            text(
                "SELECT payload->>'publisher' AS name, count(DISTINCT source_id) AS n, "
                "count(*) FILTER (WHERE payload->>'backfill' IS NULL "
                "AND seen_at >= :open AND seen_at < :close) AS live FROM events "
                "WHERE kind = 'news' AND published_at >= :a AND published_at < :b GROUP BY 1"
            ),
            {
                "a": trading_day_start_utc(day),
                "b": trading_day_end_utc(day),
                "open": datetime.combine(day, MARKET_OPEN, MARKET_TZ),
                "close": datetime.combine(day, effective_close_time(day), MARKET_TZ),
            },
        )
        came = {r.name: (int(r.n), int(r.live)) for r in rows}
    out = {}
    for p in publishers:
        (n, live), floor = came.get(p.name, (0, 0)), p.quiet_floor if _quiet(day) else p.floor
        trouble, excused = None, False
        if n < floor:
            trouble = (
                f"{_said(n, 'article')} from {p.name} came for {day:%A %-d %B}. A day like it "
                f"should bring at least {floor}. The bots may be deciding without fresh news."
            )
        elif not live and not (excused := await is_halted(engine)):  # halted, it does not look
            trouble = (
                f"No article from {p.name} reached the live news feed while the market was open "
                f"on {day:%A %-d %B}. The day's {n} came only with the evening's refill."
            )
        out[f"news:{p.name}"] = Verdict(f"News from {p.name} is missing", trouble, excused)
    return out


async def filings(engine: AsyncEngine, day: date) -> dict[str, Verdict]:
    read = await filings_read(engine)
    closed = last_close(datetime.combine(day, MARKET_CLOSE, MARKET_TZ))
    trouble = None
    if read is None or read < closed:
        last = f"{read.astimezone(MARKET_TZ):%A %-d %B, %H:%M} New York time" if read else "never"
        trouble = (
            "The SEC filings of the companies that are halal, held or watched were not read "
            f"after the close of {day:%A %-d %B}. Last full reading: {last}. A company's results "
            "or a warning may be out without the bots knowing."
        )
    return {"filings": Verdict("Company filings were not read", trouble)}


async def day_trader(engine: AsyncEngine, day: date) -> dict[str, Verdict]:
    async with engine.connect() as conn:
        row = (
            await conn.execute(
                text(
                    "SELECT count(*) AS asked, count(*) FILTER (WHERE prompt_summary IS NULL "
                    "OR prompt_summary NOT LIKE 'FAILED %') AS usable FROM llm_decisions "
                    "WHERE timestamp >= :a AND timestamp < :b"
                ),
                {"a": trading_day_start_utc(day), "b": trading_day_end_utc(day)},
            )
        ).one()
    trouble, excused = None, False
    if row.asked and not row.usable:
        trouble = (
            f"On {day:%A %-d %B} the day trader asked its model {row.asked} times and got no "
            "usable answer, so it decided nothing. Often the model's account is out of money. "
            "`halal-trader llm-decisions list` shows the replies."
        )
    elif not row.asked and not (excused := await is_halted(engine)):  # somebody's choice
        trouble = (
            f"On {day:%A %-d %B} the day trader did not ask its model once, so it decided "
            "nothing. Its drawdown breaker or its risk limits may be holding it, or it was down."
        )
    return {"answers:day-trader": Verdict("The day trader has no answers", trouble, excused)}


async def agents(engine: AsyncEngine, day: date, *, budget_usd: float) -> dict[str, Verdict]:
    key, title = "answers:agents", "Trading agents have no answers"
    beat = await read_beat(engine, AGENT_PROCESS)
    if beat is None or not (beat.detail or {}).get("enabled", True):
        return {key: Verdict(title, excused=True)}  # not run here
    async with engine.connect() as conn:
        rows = await conn.execute(
            text(
                "SELECT book, count(*) FILTER (WHERE day = :d) AS sat, count(*) FILTER ("
                "WHERE day = :d AND turns > 0 AND status IN ('done', 'out_of_turns', "
                "'out_of_budget') AND (status <> 'done' OR summary <> '')) AS usable "
                "FROM agent_sessions WHERE day <= :d AND book = ANY(:b) GROUP BY book"
            ),
            {"d": day, "b": list(AGENT_BOOKS)},
        )
        without = {r.book: int(r.sat) for r in rows if not r.usable}
    copies = {b for b, sat in without.items() if not sat} - set(AGENT_PAIRS[0])
    unpaid = bool(copies) and await _copies_unpaid(engine, day, budget_usd)
    if unpaid:
        without = {b: sat for b, sat in without.items() if b not in copies}
    trouble = None
    if without:
        names = ", ".join(b for b in AGENT_BOOKS if b in without)
        trouble = (
            f"On {day:%A %-d %B} these books got no usable answer from their model all session, "
            f"or never sat down: {names}. They hold what they held; nothing new was decided."
        )
    return {key: Verdict(title, trouble, excused=unpaid and trouble is None)}


async def _copies_unpaid(engine: AsyncEngine, day: date, budget_usd: float) -> bool:
    """The copied pairs stop by design once their share of the month's budget is spent."""
    from halal_trader.agent.runner import COPIES_SHARE
    from halal_trader.core.llm.spend import pool_members

    async with engine.connect() as conn:
        spent = await conn.scalar(
            text(
                "SELECT coalesce(sum(spent_usd), 0) FROM llm_spend "
                "WHERE consumer = ANY(:c) AND day >= :a AND day <= :b"
            ),
            {"c": sorted(pool_members("agent")), "a": day.replace(day=1), "b": day},
        )
    return float(spent or 0) >= COPIES_SHARE * budget_usd


async def judge(
    engine: AsyncEngine, now: datetime, *, budget_usd: float
) -> tuple[dict[str, Verdict], set[str]]:
    """Every verdict on the last session, and the kinds that could not be judged."""
    day = previous_trading_day(morning_of(now))
    rules: dict[str, Callable[[], Awaitable[dict[str, Verdict]]]] = {
        "news": lambda: news(engine, day),
        "filings": lambda: filings(engine, day),
        "answers:day-trader": lambda: day_trader(engine, day),
        "answers:agents": lambda: agents(engine, day, budget_usd=budget_usd),
    }
    out: dict[str, Verdict] = {}
    unknown: set[str] = set()
    for kind, rule in rules.items():
        try:
            out |= await rule()
        except Exception as exc:  # noqa: BLE001 -- one unread table must not silence the rest
            logger.warning("data alarm: %s could not be judged: %r", kind, exc)
            unknown.add(kind)
    return out, unknown


async def ring(
    engine: AsyncEngine,
    sink: AlertSink,
    sender: Sender,
    rung: dict[str, str],
    *,
    budget_usd: float,
    now: datetime | None = None,
) -> dict[str, str]:
    """One pass. ``rung`` is each open alarm and the day its message last went out; returns
    it as it now stands. A message that was not delivered changes nothing: the next pass,
    minutes later, tries again."""
    now = now or datetime.now(UTC)
    today = morning_of(now).isoformat()
    verdicts, unknown = await judge(engine, now, budget_usd=budget_usd)
    # What could not be judged stays as it was; a publisher no longer counted on is dropped.
    after = {
        k: d for k, d in rung.items() if k in verdicts or any(k.startswith(u) for u in unknown)
    }
    for key, v in verdicts.items():
        if v.trouble is not None:
            if rung.get(key) == today:
                continue
            logger.warning("data alarm: %s: %s", v.title, v.trouble)
            if await sink.notify(
                v.title, f"{v.trouble}\nThis message comes daily until it is mended."
            ):
                after[key] = today
        elif key in rung and not v.excused:
            title = html.escape(v.title)
            if await sender.send(
                f"✅ <b>No longer true: {title}</b>\nThe last session was good again."
            ):
                del after[key]
    return after


def _said(n: int, what: str) -> str:
    return f"No {what}s" if n == 0 else f"Only {n} {what}{'' if n == 1 else 's'}"
