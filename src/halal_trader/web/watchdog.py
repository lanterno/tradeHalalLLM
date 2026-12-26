"""The fleet's watchdog: alert when a process or a daily job stops beating.

It runs in the web, a separate container from the bots, so a
dead bot cannot silence its own alarm. Every few minutes it judges the
heartbeat rows (core/heartbeat.py:assess) and sends a Telegram message when
a watched component goes stale, and another when it comes back.

What it has alerted is kept in its own heartbeat row (``web.watchdog``), so
a restarted web neither repeats an alert nor forgets to send the recovery.
A component must fail two checks in a row before it alerts: a deploy that
restarts the bot for a minute or two is not an outage.

A beat says that a job ran, not that its data came: ``web/data_alarm.py`` asks
that, on the same pass, and keeps its open alarms in the same row (``data``).
"""

from __future__ import annotations

import asyncio
import html
import logging
from datetime import UTC, datetime
from typing import Any, Protocol

from sqlalchemy.ext.asyncio import AsyncEngine

from halal_trader.core.heartbeat import (
    AGENT_PROCESS,
    CONTINUOUS,
    DAILY_JOBS,
    MARKET_SNAPSHOT,
    STOCK_CYCLE,
    WATCHDOG,
    Beat,
    Status,
    assess,
    beat,
    cycles_due_at,
    read_beats,
)
from halal_trader.notifications.telegram import AlertSink, TelegramNotifier
from halal_trader.web import data_alarm

logger = logging.getLogger(__name__)

WATCHED: tuple[str, ...] = (
    *CONTINUOUS,
    AGENT_PROCESS,
    STOCK_CYCLE,
    MARKET_SNAPSHOT,
    *DAILY_JOBS,
)

_WHAT = {
    "stock.process": "The stock bot",
    "agent.process": "The trading agent",
    "stock.monitor": "The stop-loss / take-profit monitor",
    "stock.cycle": "The day-trader's cycle",
    "market.snapshot": "The per-minute market snapshot",
    "recommendation.daily": "The daily recommendation job",
    "stock.eod": "The end-of-day job",
    "stock.ledger": "The broker-ledger sync",
    "research.daily": "The evening research run",
    "core.trade": "The core portfolio's 15:40 run",
    "digest.weekly": "The weekly digest",
}


class Sender(Protocol):
    @property
    def enabled(self) -> bool: ...

    async def send(self, message: str, *, parse_mode: str = ...) -> bool: ...


def _state(beats: dict[str, Beat]) -> tuple[set[str], set[str]]:
    detail = beats[WATCHDOG].detail if WATCHDOG in beats else None
    detail = detail if isinstance(detail, dict) else {}
    return set(detail.get("alerting") or []), set(detail.get("suspect") or [])


async def check_once(
    engine: AsyncEngine,
    sender: Sender | None,
    *,
    now: datetime | None = None,
    sink: AlertSink | None = None,
    agent_budget_usd: float = 0.0,
) -> dict[str, list[str]]:
    """One watchdog pass. Returns what it alerted and what recovered (for tests).
    The data is judged too when there is a ``sink`` to ring through."""
    now = now or datetime.now(UTC)
    beats = await read_beats(engine)
    alerting, suspect = _state(beats)
    statuses = assess(
        beats,
        now=now,
        cycles_due=cycles_due_at(now),
    )
    failing = {c for c in WATCHED if statuses.get(c, Status("ok")).failing}
    can_send = sender is not None and sender.enabled

    sent: list[str] = []
    for component in sorted((failing & suspect) - alerting):
        st = statuses[component]
        message = (
            f"\U0001f6a8 <b>{html.escape(_WHAT.get(component, component))} stopped "
            f"({html.escape(component)})</b>\n{html.escape(st.reason or st.status)}"
        )
        if not can_send or await _send(sender, message):
            alerting.add(component)
            sent.append(component)

    alerting &= set(WATCHED)  # one no longer watched did not come back: it was retired
    recovered: list[str] = []
    for component in sorted(alerting - failing):
        message = (
            f"✅ <b>{html.escape(_WHAT.get(component, component))} is back "
            f"({html.escape(component)})</b>"
        )
        if not can_send or await _send(sender, message):
            alerting.discard(component)
            recovered.append(component)

    if sent or recovered:
        logger.warning("watchdog: alerted %s, recovered %s", sent, recovered)
    detail: dict[str, Any] = {"alerting": sorted(alerting), "suspect": sorted(failing)}
    data = dict((beats[WATCHDOG].detail or {}).get("data") or {}) if WATCHDOG in beats else {}
    if sink is not None and sender is not None:
        data = await data_alarm.ring(
            engine, sink, sender, data, budget_usd=agent_budget_usd, now=now
        )
    if data:
        detail["data"] = data
    await beat(engine, WATCHDOG, detail, now=now)
    return {"alerted": sent, "recovered": recovered}


async def _send(sender: Sender | None, message: str) -> bool:
    if sender is None:
        return False
    try:
        return bool(await sender.send(message))
    except Exception as exc:  # noqa: BLE001 -- retried on the next pass
        logger.warning("watchdog alert not sent: %r", exc)
        return False


async def run(
    engine: AsyncEngine,
    sender: TelegramNotifier,
    *,
    interval_s: float,
    agent_budget_usd: float,
) -> None:
    """Check every ``interval_s`` until cancelled, starting one interval in.

    The first pass waits a full interval so a fleet restart (every container
    at once) has time to beat before anything is judged.
    """
    sink = AlertSink(sender)
    while True:
        await asyncio.sleep(interval_s)
        try:
            await check_once(engine, sender, sink=sink, agent_budget_usd=agent_budget_usd)
        except Exception as exc:  # noqa: BLE001 -- the watchdog must outlive a bad pass
            logger.warning("watchdog pass failed: %r", exc)
