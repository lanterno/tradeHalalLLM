"""Stock trades repository.

Owns the ``trades`` table — order intents, fills, exits — used by the
stock executor + monitor + reconcile loop. The matching ``TradeRepo``
Protocol lives in ``protocols.py``.
"""

from __future__ import annotations

import logging
from datetime import UTC, date, datetime, timedelta
from typing import Any

from sqlalchemy.ext.asyncio import AsyncEngine
from sqlmodel import col, select
from sqlmodel.ext.asyncio.session import AsyncSession

from halal_trader.db.models import Trade
from halal_trader.domain.status import TradeStatus
from halal_trader.market_hours import (
    today_eastern,
    trading_day_end_utc,
    trading_day_start_utc,
)
from halal_trader.portfolio.core_account import configured_day_trader

logger = logging.getLogger(__name__)

# Statuses of an order that never held a share, so is never a position.
NEVER_FILLED = (TradeStatus.REJECTED.value, TradeStatus.CANCELED.value)
_DUST = 1e-6  # of a share: less than this left is nothing left


class TradeRepoImpl:
    """Concrete implementation of :class:`TradeRepo` for stocks."""

    def __init__(self, engine: AsyncEngine, account: str | None = None) -> None:
        self._engine = engine
        # Reads and writes are of this account only (default: the configured one).
        self._account = account or configured_day_trader()

    async def record_trade(
        self,
        symbol: str,
        side: str,
        quantity: float,
        price: float | None = None,
        order_id: str | None = None,
        status: str = "pending",
        llm_reasoning: str | None = None,
        submitted_at: datetime | None = None,
        filled_at: datetime | None = None,
        filled_price: float | None = None,
        filled_quantity: float | None = None,
        halal_screening_id: int | None = None,
        stop_loss: float | None = None,
        target_price: float | None = None,
        paper_slippage_pct: float | None = None,
        entry_type: str | None = None,
        risk_level: int | None = None,
    ) -> int:
        trade = Trade(
            account=self._account,
            symbol=symbol,
            side=side,
            quantity=quantity,
            price=price,
            order_id=order_id,
            status=status,
            llm_reasoning=llm_reasoning,
            submitted_at=submitted_at,
            filled_at=filled_at,
            filled_price=filled_price,
            filled_quantity=filled_quantity,
            halal_screening_id=halal_screening_id,
            stop_loss=stop_loss,
            target_price=target_price,
            paper_slippage_pct=paper_slippage_pct,
            entry_type=entry_type,
            risk_level=risk_level,
        )
        async with AsyncSession(self._engine) as session:
            session.add(trade)
            await session.commit()
            await session.refresh(trade)
            assert trade.id is not None
            return trade.id

    async def get_today_trades(self) -> list[dict[str, Any]]:
        today = today_eastern()
        day_start = trading_day_start_utc(today)
        day_end = trading_day_end_utc(today)
        async with AsyncSession(self._engine) as session:
            statement = (
                select(Trade)
                .where(Trade.account == self._account)
                .where(Trade.timestamp >= day_start)
                .where(Trade.timestamp < day_end)
                .order_by(col(Trade.timestamp).desc())
            )
            results = await session.exec(statement)
            return [r.model_dump() for r in results.all()]

    async def get_recent_trades(self, limit: int = 50) -> list[dict[str, Any]]:
        return await self.find_trades(limit=limit)

    async def find_trades(
        self,
        *,
        limit: int = 50,
        offset: int = 0,
        symbol: str | None = None,
        side: str | None = None,
        status: str | None = None,
        first_day: date | None = None,
        last_day: date | None = None,
    ) -> list[dict[str, Any]]:
        """A page of trades, newest first, filtered before the page is cut.

        ``first_day``/``last_day`` are Eastern trading days, both inclusive.
        """
        statement = select(Trade).where(Trade.account == self._account)
        if symbol:
            statement = statement.where(Trade.symbol == symbol)
        if side:
            statement = statement.where(Trade.side == side)
        if status:
            statement = statement.where(Trade.status == status)
        if first_day is not None:
            statement = statement.where(Trade.timestamp >= trading_day_start_utc(first_day))
        if last_day is not None:
            statement = statement.where(Trade.timestamp < trading_day_end_utc(last_day))
        statement = (
            statement.order_by(col(Trade.timestamp).desc(), col(Trade.id).desc())
            .offset(offset)
            .limit(limit)
        )
        async with AsyncSession(self._engine) as session:
            results = await session.exec(statement)
            return [r.model_dump() for r in results.all()]

    async def get_open_trades(self) -> list[Trade]:
        """Stock trades with status != 'closed' and an SL/TP set."""
        async with AsyncSession(self._engine) as session:
            statement = (
                select(Trade)
                .where(Trade.account == self._account)
                .where(col(Trade.closed_at).is_(None))
                .where(Trade.side == "buy")
                # An order the broker refused or that expired never held a
                # share: it is not a position (three rejected buys from July
                # showed as open on the Positions page).
                .where(col(Trade.status).not_in(NEVER_FILLED))
            )
            results = await session.exec(statement)
            return list(results.all())

    async def get_recently_closed(self, *, minutes: int = 60) -> list[dict[str, Any]]:
        """Closed stock trades (BUYs whose ``closed_at`` is within the window).

        The LLM uses this to avoid re-buying a symbol it just sold —
        the prompt only shows current positions, not recent exits, so
        without surfacing this the bot can flip out and back into the
        same symbol on consecutive cycles (observed 2026-05-21 13:15
        → 13:30 on AMZN: sold then re-bought 15 min later).
        """
        cutoff = datetime.now(UTC) - timedelta(minutes=minutes)
        async with AsyncSession(self._engine) as session:
            statement = (
                select(Trade)
                .where(Trade.account == self._account)
                .where(Trade.side == "buy")
                .where(col(Trade.closed_at).is_not(None))
                .where(col(Trade.closed_at) >= cutoff)
                .order_by(col(Trade.closed_at).desc())
            )
            results = await session.exec(statement)
            return [r.model_dump() for r in results.all()]

    async def get_recent_sells(self, *, minutes: int = 60) -> list[dict[str, Any]]:
        """SELL trades created within the window.

        Companion to ``get_recently_closed`` for the executor's
        re-entry cooldown — captures LLM-initiated SELLs whose
        ``close_open_trades_for_symbol`` write may have lagged or
        (for rows that predate that fix) never fired. Using
        ``Trade.timestamp`` rather than a separate close-time column
        because SELLs are terminal events in their own right.
        """
        cutoff = datetime.now(UTC) - timedelta(minutes=minutes)
        async with AsyncSession(self._engine) as session:
            statement = (
                select(Trade)
                .where(Trade.account == self._account)
                .where(Trade.side == "sell")
                .where(Trade.timestamp >= cutoff)
                .order_by(col(Trade.timestamp).desc())
            )
            results = await session.exec(statement)
            return [r.model_dump() for r in results.all()]

    async def close_trade(self, trade_id: int, exit_price: float, exit_reason: str) -> None:
        """Mark a stock trade as closed with exit price + reason."""
        async with AsyncSession(self._engine) as session:
            trade = await session.get(Trade, trade_id)
            if trade is None:
                return
            trade.exit_price = exit_price
            trade.exit_reason = exit_reason
            trade.closed_at = datetime.now(UTC)
            trade.status = "closed"
            session.add(trade)
            await session.commit()

    async def settle_trade(
        self,
        trade_id: int,
        *,
        status: str,
        order_id: str,
        filled_at: datetime | None,
        filled_price: float | None,
        filled_quantity: float,
        risk_levels: tuple[float | None, float | None] | None = None,
        paper_slippage_pct: float | None = None,
    ) -> None:
        """Enter what became of a buy that was recorded before it was sent.

        A trade the monitor has closed meanwhile stays closed: only its fill is
        entered. ``risk_levels`` (stop, target) replace the recorded ones when given.
        """
        async with AsyncSession(self._engine) as session:
            trade = await session.get(Trade, trade_id, with_for_update=True)
            if trade is None:
                return
            trade.order_id = order_id or trade.order_id
            trade.filled_at = filled_at
            trade.filled_price = filled_price
            trade.filled_quantity = filled_quantity
            if filled_price:
                trade.price = filled_price
            if paper_slippage_pct is not None:
                trade.paper_slippage_pct = paper_slippage_pct
            if trade.closed_at is None:
                trade.status = status
                if risk_levels is not None:
                    trade.stop_loss, trade.target_price = risk_levels
            session.add(trade)
            await session.commit()

    async def close_open_trades_for_symbol(
        self,
        symbol: str,
        exit_price: float,
        exit_reason: str,
        quantity: float | None = None,
    ) -> int:
        """Mark open BUYs for ``symbol`` as closed: all, or the oldest ``quantity`` shares.

        A buy that is only partly sold is split in two: the sold shares become a
        closed row of their own, the rest stay open under the original id, which
        its resting stop is named after. The two still add up to the order, so
        the ledger's buys minus sells is unchanged.

        Called from the executor's ``_execute_sell`` so an LLM-initiated
        SELL doesn't just record a SELL row but also stamps ``closed_at``
        on the underlying open BUY(s). Without this, the recent-close
        cooldown query missed LLM exits and same-symbol re-buys leaked
        through (observed 2026-05-21 14:45 ET: QCOM sold 14:30, bought
        back 14:45 — cooldown was blind because the BUY's ``closed_at``
        stayed NULL).
        """
        async with AsyncSession(self._engine) as session:
            statement = (
                select(Trade)
                .where(Trade.account == self._account)
                .where(Trade.side == "buy")
                .where(Trade.symbol == symbol)
                .where(col(Trade.closed_at).is_(None))
                .where(col(Trade.status).not_in(NEVER_FILLED))
                .order_by(col(Trade.id))
            )
            results = await session.exec(statement)
            trades = list(results.all())
            now = datetime.now(UTC)
            count = 0
            left = quantity
            for trade in trades:
                if left is not None:
                    held = float(trade.filled_quantity or trade.quantity)
                    if left <= _DUST:
                        break
                    if held - left > _DUST:
                        sold = Trade(**trade.model_dump(exclude={"id"}))
                        sold.quantity = sold.filled_quantity = left
                        trade.quantity = trade.filled_quantity = round(held - left, 9)
                        session.add(trade)
                        trade = sold
                        left = 0.0
                    else:
                        left -= held
                trade.exit_price = exit_price
                trade.exit_reason = exit_reason
                trade.closed_at = now
                trade.status = "closed"
                session.add(trade)
                count += 1
            await session.commit()
            return count

    async def update_stock_trade_stop_loss(
        self, trade_id: int, new_stop_loss: float, high_water: float | None = None
    ) -> None:
        """Ratchet up the stop_loss on a stock trade (trailing-stop helper).

        ``high_water`` is the price the ratchet was computed from; it is
        persisted with the stop so a restarted monitor can tell a stop the
        price really reached from one recorded above an unreached entry.
        """
        async with AsyncSession(self._engine) as session:
            trade = await session.get(Trade, trade_id)
            if trade is None:
                return
            trade.stop_loss = new_stop_loss
            if high_water is not None:
                trade.high_water_price = max(high_water, trade.high_water_price or 0.0)
            session.add(trade)
            await session.commit()

    async def get_completed_stock_round_trips(
        self, limit: int = 100, lookback_days: int | None = None
    ) -> list[dict[str, Any]]:
        """Closed stock round-trips reshaped for the analytics layer.

        Returns the canonical round-trip dict shape that
        ``portfolio.analytics`` and the self-review read.
        """
        async with AsyncSession(self._engine) as session:
            statement = (
                select(Trade)
                .where(Trade.account == self._account)
                .where(Trade.side == "buy")
                .where(col(Trade.closed_at).is_not(None))
                .order_by(col(Trade.closed_at).desc())
            )
            if lookback_days is not None:
                cutoff = datetime.now(UTC) - timedelta(days=lookback_days)
                statement = statement.where(col(Trade.closed_at) >= cutoff)
            statement = statement.limit(limit)

            results = await session.exec(statement)
            round_trips = []
            skipped_no_entry = 0
            for trade in results.all():
                entry = trade.filled_price or trade.price or 0
                exit_p = trade.exit_price or 0
                # A round-trip with no known entry price has UNKNOWABLE P&L —
                # ``(exit_p - 0) * qty`` would book the entire exit value as a
                # phantom gain (e.g. one AAPL row = +$14k), which is exactly
                # what inflated the LLM's RECENT PERFORMANCE block to a fake
                # ~+$71k / PF 29.9. Such rows come from a since-fixed entry
                # price-extraction bug (2026-06-03/04). Drop them rather than
                # poison every downstream stat.
                if entry <= 0:
                    skipped_no_entry += 1
                    continue
                pnl = (exit_p - entry) * trade.quantity
                pnl_pct = (exit_p - entry) / entry if entry > 0 else 0
                duration_min = 0.0
                if trade.closed_at and trade.timestamp:
                    duration_min = (trade.closed_at - trade.timestamp).total_seconds() / 60
                round_trips.append(
                    {
                        "id": trade.id,
                        "symbol": trade.symbol,
                        "buy_price": entry,
                        "sell_price": exit_p,
                        "quantity": trade.quantity,
                        "pnl": pnl,
                        "pnl_pct": pnl_pct,
                        "duration_minutes": duration_min,
                        "exit_reason": trade.exit_reason,
                        "opened_at": trade.timestamp,
                        "closed_at": trade.closed_at,
                    }
                )
            if skipped_no_entry:
                logger.warning(
                    "Excluded %d closed stock trade(s) with no recorded entry "
                    "price from round-trip stats (unknowable P&L)",
                    skipped_no_entry,
                )
            return round_trips
