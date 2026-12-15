"""Stock daily P&L repository.

Owns the ``daily_pnl`` table — one row per account and trading day with
starting/ending equity and realized P&L. Matching ``StockPnlRepo``
Protocol in ``protocols.py``.
"""

from __future__ import annotations

from datetime import date
from typing import Any

from sqlalchemy.ext.asyncio import AsyncEngine
from sqlmodel import col, select
from sqlmodel.ext.asyncio.session import AsyncSession

from halal_trader.db.models import DailyPnl
from halal_trader.market_hours import today_eastern
from halal_trader.portfolio.core_account import configured_day_trader


class StockPnlRepoImpl:
    """Concrete implementation of :class:`StockPnlRepo`."""

    def __init__(self, engine: AsyncEngine, account: str | None = None) -> None:
        self._engine = engine
        # Reads and writes are of this account only (default: the configured one).
        self._account = account or configured_day_trader()

    async def start_day(self, starting_equity: float) -> float:
        """Record today's starting equity once; return the one on record.

        Insert-if-absent: the first call of the (Eastern) day wins, and a
        later call -- a restart at 15:00 -- gets the morning's figure back
        rather than re-basing the daily loss limit on the current equity.
        """
        today = today_eastern().isoformat()
        async with AsyncSession(self._engine) as session:
            statement = (
                select(DailyPnl)
                .where(DailyPnl.account == self._account)
                .where(DailyPnl.date == today)
            )
            result = await session.exec(statement)
            existing = result.first()
            if existing is not None:
                return float(existing.starting_equity)
            session.add(
                DailyPnl(account=self._account, date=today, starting_equity=starting_equity)
            )
            await session.commit()
            return starting_equity

    async def end_day(self, ending_equity: float, realized_pnl: float, trades_count: int) -> None:
        today = today_eastern().isoformat()
        async with AsyncSession(self._engine) as session:
            statement = (
                select(DailyPnl)
                .where(DailyPnl.account == self._account)
                .where(DailyPnl.date == today)
            )
            result = await session.exec(statement)
            row = result.first()
            if row is None:
                return
            starting = row.starting_equity
            return_pct = (ending_equity - starting) / starting if starting else 0
            row.ending_equity = ending_equity
            row.realized_pnl = realized_pnl
            row.return_pct = return_pct
            row.trades_count = trades_count
            session.add(row)
            await session.commit()

    async def get_pnl_history(
        self, limit: int = 30, *, since: date | None = None
    ) -> list[dict[str, Any]]:
        """The newest ``limit`` rows, newest first; with ``since``, only days
        on or after it (a calendar window, where ``limit`` alone counts rows
        and a 30-row window spanned June to October across idle months)."""
        async with AsyncSession(self._engine) as session:
            statement = select(DailyPnl).where(DailyPnl.account == self._account)
            if since is not None:
                statement = statement.where(col(DailyPnl.date) >= since.isoformat())
            statement = statement.order_by(col(DailyPnl.date).desc()).limit(limit)
            results = await session.exec(statement)
            return [r.model_dump() for r in results.all()]
