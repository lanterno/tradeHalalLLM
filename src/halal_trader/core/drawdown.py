"""The day trader's drawdown breaker: off its peak by the limit, it stops buying.

The operator's rule (2026-10-27, HAL-12): the peak is the highest end-of-day
equity of the last 20 trading days. Once equity is ``max_drawdown_pct`` below
it, new buys stay off until the operator resumes; exits still run.

Until 2026-12-16 the peak lived in an engine built anew on every cycle, so it
always equalled the current equity and the breaker could never trip. Both the
peak (from ``daily_pnl``) and the trip (``drawdown_breaker``) are now read from
the database, so a restart resets neither. They belong to one account: paper's
history never trips the live account, and a trip leaves the core alone (the
kill-switch is the control that stops everything).

``resume`` also restarts the peak. Without that, equity would still be below
the old peak and the next cycle would trip again.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any

from sqlalchemy.ext.asyncio import AsyncEngine, AsyncSession
from sqlmodel import col, select

from halal_trader.db.models import DailyPnl, DrawdownBreaker
from halal_trader.market_hours import today_eastern

PEAK_DAYS = 20


@dataclass(frozen=True)
class Drawdown:
    account: str
    equity: float
    peak: float
    tripped_at: datetime | None = None
    reason: str | None = None

    @property
    def pct(self) -> float:
        """How far equity is below the peak (0.08 = 8%); never negative."""
        return max(0.0, 1 - self.equity / self.peak) if self.peak > 0 else 0.0

    @property
    def tripped(self) -> bool:
        return self.tripped_at is not None


async def _row(session: AsyncSession, account: str) -> DrawdownBreaker | None:
    return await session.get(DrawdownBreaker, account)


async def _peak(session: AsyncSession, account: str, resumed_on: str | None) -> float:
    """The highest end-of-day equity of the last ``PEAK_DAYS`` days on record.

    A day without an end (today, or one the bot died in) counts its start. The
    day of a resume counts only its end, which came after it.
    """
    statement = select(DailyPnl).where(DailyPnl.account == account)
    if resumed_on is not None:
        statement = statement.where(col(DailyPnl.date) >= resumed_on)
    rows = await session.execute(statement.order_by(col(DailyPnl.date).desc()).limit(PEAK_DAYS))
    peak = 0.0
    for day in rows.scalars():
        if day.ending_equity is not None:
            peak = max(peak, float(day.ending_equity))
        elif day.date != resumed_on:
            peak = max(peak, float(day.starting_equity))
    return peak


async def check(
    engine: AsyncEngine, account: str, *, equity: float, max_drawdown_pct: float
) -> tuple[Drawdown, bool]:
    """Read the breaker at this equity, tripping it at the limit.

    Returns the state and whether this call tripped it (the moment to alert).
    Raises when the database can't be read: a caller about to buy must not.
    """
    async with AsyncSession(engine, expire_on_commit=False) as session:
        row = await _row(session, account)
        resumed_on = row.resumed_on.isoformat() if row and row.resumed_on else None
        peak = max(equity, await _peak(session, account, resumed_on))
        if row is not None and row.tripped_at is not None:
            return Drawdown(account, equity, peak, row.tripped_at, row.reason), False
        now = Drawdown(account, equity, peak)
        if now.pct < max_drawdown_pct:
            return now, False
        row = row or DrawdownBreaker(account=account)
        row.tripped_at = datetime.now(UTC)
        row.reason = (
            f"equity ${equity:,.2f} is {now.pct:.1%} below its {PEAK_DAYS}-day peak "
            f"${peak:,.2f} (limit {max_drawdown_pct:.0%})"
        )
        session.add(row)
        await session.commit()
        return Drawdown(account, equity, peak, row.tripped_at, row.reason), True


async def get_trip(engine: AsyncEngine, account: str) -> dict[str, Any]:
    """The stored trip, for status displays."""
    async with AsyncSession(engine, expire_on_commit=False) as session:
        row = await _row(session, account)
        tripped = row is not None and row.tripped_at is not None
        return {
            "account": account,
            "tripped": tripped,
            "reason": row.reason if row and tripped else None,
            "tripped_at": row.tripped_at.isoformat() if row and row.tripped_at else None,
        }


async def resume(engine: AsyncEngine, account: str, *, resumed_by: str | None = None) -> bool:
    """Let the account buy again, its peak starting over. False if it was not tripped."""
    async with AsyncSession(engine, expire_on_commit=False) as session:
        row = await _row(session, account)
        if row is None or row.tripped_at is None:
            return False
        row.tripped_at = None
        row.resumed_on = today_eastern()
        row.resumed_by = resumed_by
        session.add(row)
        await session.commit()
        return True
