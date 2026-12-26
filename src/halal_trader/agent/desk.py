"""The agent's order desk: the only way from a decision to the broker.

One desk per book. The agent's trades its Alpaca paper account through a
``ProtectedBroker``, so every holding also has a stop resting at Alpaca; the
twin's trades sim.py. Both go through the same gates, in this order: market
open, kill-switch, our records match the broker's, drawdown breaker, the
halal screen (read at this moment, failing closed), then the sizes of reins.py.

* **Every order is written down before it is sent**, with an id of ours. A crash
  in between leaves an ``intended`` row; :meth:`Desk.recover` asks Alpaca what
  became of it before anything else is bought.
* **Exits need no permission.** The kill-switch, the breaker and the limits stop
  buys only. A stop, or a name the screen no longer passes, is sold by code.
* **A split's shares can come late.** Our record is restated on the day; until the
  broker's follows, the difference is counted at the price and is not drift.
* **A stop only goes up.**
"""

from __future__ import annotations

import asyncio
import logging
import uuid
from collections.abc import Awaitable, Callable, Iterable
from dataclasses import dataclass
from datetime import UTC, date, datetime, timedelta
from typing import Any, Protocol

from sqlalchemy import func, text
from sqlalchemy.ext.asyncio import AsyncEngine, AsyncSession
from sqlmodel import col, select

from halal_trader.agent import reins
from halal_trader.agent.reins import BookState, Held, Refused
from halal_trader.compliance import purification
from halal_trader.config import AgentSettings
from halal_trader.core import drawdown
from halal_trader.core.fills import FillResult, confirm_alpaca
from halal_trader.core.halt import is_halted
from halal_trader.data.alpaca_market import Split
from halal_trader.db.models import AgentOrder, AgentPosition, AgentWatch
from halal_trader.db.repos.stock_pnl import StockPnlRepoImpl
from halal_trader.domain.models import Account, Position
from halal_trader.halal import strict
from halal_trader.halal.sector_limits import cap_sector
from halal_trader.market_hours import (
    MARKET_TZ,
    is_market_open_local,
    today_eastern,
    trading_day_start_utc,
)
from halal_trader.trading.bars import parse_snapshot
from halal_trader.trading.executor import extract_order_id
from halal_trader.trading.protective_stops import FilledStop, SyncResult

logger = logging.getLogger(__name__)

INTENDED, UNRESOLVED = "intended", "unresolved"
FILL_TIMEOUT_S = 30.0
# A row still "intended" after this long was left by a crash, not by an order in flight.
STUCK_AFTER = timedelta(minutes=2)
QTY_TOLERANCE = 1e-4
BARE_PASSES = 4  # without a resting stop before it is worth an alert
# While today's splits are unknown, a price this far under a stop is not sold on:
# it is as likely to be a split as a crash.
SPLIT_LIKE = 0.7
# Every target is watched for the agent; the watch ends with the position.
TARGET_NOTE = "its target"
TARGET_WATCHED_PAST_REVIEW = timedelta(days=60)
# Alpaca's paper account can add a split's new shares days after the split (SNDK's of 20
# November 2026 came on the 30th). Until then it values the old count at the new price.
SPLIT_SHARES_LATE = timedelta(days=30)

Tell = Callable[[str, str], Awaitable[Any]]  # (kind, message)


class AgentBroker(Protocol):
    async def get_account_info(self) -> Account: ...
    async def get_all_positions(self) -> list[Position]: ...
    async def get_stock_snapshot(self, symbols: str) -> Any: ...
    async def place_order(
        self,
        symbol: str,
        side: str,
        quantity: float,
        order_type: str = "market",
        time_in_force: str = "day",
        *,
        client_order_id: str | None = None,
    ) -> Any: ...
    async def get_order_by_id(self, order_id: str) -> dict[str, Any]: ...
    async def get_order_by_client_id(self, client_order_id: str) -> dict[str, Any] | None: ...
    async def cancel_order(self, symbol: str, order_id: str) -> dict[str, Any]: ...
    async def sync(self, trades: Any) -> SyncResult: ...
    async def stop_sales(self, trade: Any) -> list[FilledStop]: ...


@dataclass(frozen=True, slots=True)
class BuyOrder:
    symbol: str
    weight_pct: float
    stop_price: float
    target_price: float | None
    review_in_days: int
    thesis: str
    invalidation: str


@dataclass(frozen=True, slots=True)
class _Protected:
    """An agent position as protective_stops.py reads a trade."""

    id: int
    symbol: str
    quantity: float
    filled_quantity: float
    price: float
    filled_price: float
    stop_loss: float


class Splits(Protocol):
    async def __call__(self, symbols: Iterable[str], *, start: date, end: date) -> list[Split]: ...


def _priced_as_of(p: AgentPosition) -> date:
    """The day whose share count and prices the position is kept in."""
    return p.splits_through or p.opened_at.astimezone(MARKET_TZ).date()


def _protected(p: AgentPosition) -> _Protected:
    assert p.id is not None
    return _Protected(
        p.id, p.symbol, p.quantity, p.quantity, p.entry_price, p.entry_price, p.stop_loss
    )


class Desk:
    def __init__(
        self,
        engine: AsyncEngine,
        book: str,
        broker: AgentBroker,
        limits: AgentSettings,
        *,
        tell: Tell | None = None,
        is_open: Callable[[], bool] = is_market_open_local,
        fill_timeout: float = FILL_TIMEOUT_S,
        splits: Splits | None = None,
    ) -> None:
        self.engine = engine
        self.book = book
        self.broker = broker
        self.limits = limits
        self._tell = tell
        self._is_open = is_open
        self._fill_timeout = fill_timeout
        self._splits = splits
        self._splits_seen: date | None = None  # the day they were last looked up
        self._recent_splits: list[Split] = []  # of what is held, SPLIT_SHARES_LATE back
        self._recent_read: date | None = None  # the day those were read
        self._bare: dict[str, int] = {}  # passes in a row without a resting stop
        self._pnl = StockPnlRepoImpl(engine, account=book)
        self._lock = asyncio.Lock()  # one order, or one tick, at a time
        self._screen_seen: date | None = None
        self._tickers: dict[str, tuple[date, list[str]]] = {}  # of its company, per day
        self.drift: list[str] = []  # where our record and the broker's disagree

    # ── reading ───────────────────────────────────────────────────

    async def positions(self) -> list[AgentPosition]:
        async with AsyncSession(self.engine, expire_on_commit=False) as session:
            rows = await session.execute(
                select(AgentPosition)
                .where(AgentPosition.book == self.book)
                .where(col(AgentPosition.closed_at).is_(None))
                .order_by(AgentPosition.symbol)
            )
            return list(rows.scalars())

    async def state(self) -> BookState:
        account = await self.broker.get_account_info()
        at_broker, ours = await self.broker.get_all_positions(), await self.positions()
        equity = account.effective_equity + await self._worth_on_the_way(at_broker, ours)
        start = await self._pnl.start_day(await self._last_close() or equity)
        prices = {p.symbol: p.current_price for p in at_broker}
        held = [
            Held(p.symbol, p.sector, p.quantity, prices.get(p.symbol, p.entry_price), p.stop_loss)
            for p in ours
        ]
        # Purification owed is not the book's to invest.
        owed = await purification.unpaid(self.engine, [self.book])
        async with AsyncSession(self.engine) as session:
            buys = await session.execute(
                select(func.count())
                .select_from(AgentPosition)
                .where(col(AgentPosition.book) == self.book)
                .where(col(AgentPosition.opened_at) >= trading_day_start_utc(today_eastern()))
            )
        return BookState(
            equity=equity,
            cash=min(account.cash, account.buying_power) - owed,
            held=held,
            buys_today=int(buys.scalar() or 0),
            day_start_equity=start,
        )

    async def _last_close(self) -> float | None:
        """The book's equity at its last close: the day is measured from there, so a
        gap overnight counts against the daily loss limit."""
        today = today_eastern().isoformat()
        for day in await self._pnl.get_pnl_history(limit=2):
            if day["date"] < today and day["ending_equity"]:
                return float(day["ending_equity"])
        return None

    async def day_is_closed(self) -> bool:
        today = today_eastern().isoformat()
        newest = await self._pnl.get_pnl_history(limit=1)
        return bool(newest and newest[0]["date"] == today and newest[0]["ending_equity"])

    async def price(self, symbol: str) -> float:
        snap = parse_snapshot(await self.broker.get_stock_snapshot(symbol) or {}, symbol)
        last = snap and (snap.last_trade or snap.daily_close)
        if not last:
            raise Refused(f"no price for {symbol}")
        return float(last)

    # ── the model's orders ────────────────────────────────────────

    async def buy(self, order: BuyOrder, *, session_id: int | None) -> dict[str, Any]:
        """Through every gate, or ``Refused``. Returns what was bought."""
        symbol = order.symbol.upper().strip()
        async with self._lock:
            try:
                return await self._buy(symbol, order, session_id)
            except Refused as why:
                await self._record_refusal(symbol, order, session_id, str(why))
                raise

    async def _buy(self, symbol: str, order: BuyOrder, session_id: int | None) -> dict[str, Any]:
        if not (order.thesis.strip() and order.invalidation.strip()):
            raise Refused("a buy needs a thesis and what would prove it wrong")
        if not self._is_open():
            raise Refused("the market is closed")
        if await is_halted(self.engine):
            raise Refused("the kill-switch is on: no buys")
        if await self._stuck_orders():
            raise Refused("an earlier order's outcome is not known yet")
        state = await self.state()
        if self._compare(await self.broker.get_all_positions(), await self.positions()):
            raise Refused("the broker's holdings do not match our record: " + "; ".join(self.drift))
        await self._check_drawdown(state.equity)
        reins.check_room(state, symbol, self.limits)

        today = today_eastern()
        verdict = await strict.verdict(self.engine, symbol, today=today)
        if not verdict.halal or verdict.screen_as_of is None:
            raise Refused(f"not halal: {verdict.reason}")
        [row] = await strict.screen_rows(self.engine, verdict.screen_as_of, symbols=[symbol])
        sector = cap_sector(symbol, row.sic_description)
        price = await self.price(symbol)
        if price < self.limits.min_price:
            raise Refused(f"${price:.2f} is under the ${self.limits.min_price:.0f} minimum price")
        await self._check_traded_enough(symbol)
        reins.check_stop(price, order.stop_price, self.limits)
        if order.target_price is not None and order.target_price <= price:
            raise Refused(f"the target must be above the price ${price:.2f}")
        sized = reins.size(
            state,
            sector=sector,
            price=price,
            stop=order.stop_price,
            weight_pct=order.weight_pct,
            limits=self.limits,
        )
        detail = {
            "sector": sector,
            "stop": round(order.stop_price, 2),
            "target": order.target_price,
            "review_on": (today + timedelta(days=max(1, order.review_in_days))).isoformat(),
            "thesis": order.thesis,
            "invalidation": order.invalidation,
            "screen_as_of": verdict.screen_as_of.isoformat(),
            "bound_by": sized.bound_by,
        }
        sent = await self._intend(symbol, "buy", sized.quantity, price, session_id, None, detail)
        fill = await self._send(sent)
        position = await self._book_buy(sent, fill)
        if position is None:
            raise Refused(f"the broker did not fill it ({fill.status})")
        await self._say(
            "agent.buy",
            f"bought {position.quantity:g} {symbol} at ${position.entry_price:,.2f} "
            f"(stop ${position.stop_loss:,.2f}): {position.thesis}",
        )
        return {
            "bought": symbol,
            "shares": position.quantity,
            "price": round(position.entry_price, 2),
            "dollars": round(position.quantity * position.entry_price, 2),
            "pct_of_equity": round(
                100 * position.quantity * position.entry_price / state.equity, 1
            ),
            "stop": position.stop_loss,
            "size_set_by": sized.bound_by,
            **(
                {
                    "target_watch": f"set at ${position.target_price:,.2f}: you are woken when "
                    "it is reached, so set no watch of your own there"
                }
                if position.target_price
                else {}
            ),
        }

    async def close(
        self, symbol: str, *, kind: str, reason: str, session_id: int | None
    ) -> dict[str, Any]:
        async with self._lock:
            position = await self._held(symbol)
            if not self._is_open():
                raise Refused("the market is closed")
            price = await self.price(position.symbol)
            return await self._close(position, kind, reason, price, session_id)

    async def raise_stop(self, symbol: str, stop: float) -> dict[str, Any]:
        async with self._lock:
            position = await self._held(symbol)
            price = await self.price(position.symbol)
            stop = round(stop, 2)
            if stop <= position.stop_loss:
                raise Refused(f"a stop only goes up; it is ${position.stop_loss:.2f} now")
            if stop >= price * (1 - self.limits.min_stop_distance / 2):
                raise Refused(
                    f"${stop:.2f} is too close to the price ${price:.2f}; use close_position "
                    "to leave now"
                )
            was = position.stop_loss
            position.stop_loss = stop
            await self._save(position)
            return {"symbol": position.symbol, "stop_was": was, "stop": stop}

    async def _held(self, symbol: str) -> AgentPosition:
        symbol = symbol.upper().strip()
        for p in await self.positions():
            if p.symbol == symbol:
                return p
        raise Refused(f"{symbol} is not held")

    # ── what code does by itself ──────────────────────────────────

    async def tick(self) -> None:
        """One pass: settle what is unknown, then stops, then the halal screen."""
        async with self._lock:
            await self._recover()
            await self._apply_splits()
            positions = await self.positions()
            result = await self.broker.sync([_protected(p) for p in positions])
            for p in positions:
                if p.id in result.filled:
                    stop = result.filled[p.id]
                    await self._book_stop(p, stop.order_id, stop.price, stop.quantity)
            await self._report_bare(result.unprotected)

            at_broker = await self.broker.get_all_positions()
            await self._book_partial_stops(at_broker)
            prices = {p.symbol: p.current_price for p in at_broker}
            for p in await self.positions():
                price = prices.get(p.symbol)
                if price is None:
                    continue
                if price <= p.stop_loss:
                    if self._splits_unknown() and price < SPLIT_LIKE * p.stop_loss:
                        await self._say(
                            "agent.split_unknown",
                            f"{p.symbol} is at ${price:.2f}, far under its stop, and today's "
                            "splits could not be read: not sold until they can be",
                        )
                        continue
                    await self._sell_by_rule(p, "stop", f"stop ${p.stop_loss:.2f} reached", price)
                elif price > p.high_water:
                    p.high_water = price
                    await self._save(p)
            await self._sell_what_is_no_longer_halal()
            before = self.drift
            now = self._compare(await self.broker.get_all_positions(), await self.positions())
            if now and now != before:
                await self._say("agent.drift", "holdings do not match: " + "; ".join(now))

    async def _report_bare(self, symbols: list[str]) -> None:
        self._bare = {s: self._bare.get(s, 0) + 1 for s in set(symbols)}
        if stuck := sorted(s for s, n in self._bare.items() if n >= BARE_PASSES):
            await self._say(
                "agent.stop.unprotected", f"no stop rests at the broker under {', '.join(stuck)}"
            )

    async def _book_partial_stops(self, at_broker: list[Position]) -> None:
        """Enter what a stop sold before it was cancelled half-way."""
        held = {p.symbol: float(p.qty) for p in at_broker}
        for p in await self.positions():
            if p.quantity - held.get(p.symbol, 0.0) <= QTY_TOLERANCE:
                continue
            for sale in await self.broker.stop_sales(_protected(p)):
                if p.closed_at is None and not await self._is_booked(sale.order_id):
                    await self._book_stop(p, sale.order_id, sale.price, sale.quantity)

    async def _is_booked(self, broker_order_id: str) -> bool:
        async with AsyncSession(self.engine) as session:
            found = await session.execute(
                select(AgentOrder.id)
                .where(AgentOrder.book == self.book)
                .where(AgentOrder.broker_order_id == broker_order_id)
            )
            return found.first() is not None

    def _splits_unknown(self) -> bool:
        return self._splits is not None and self._splits_seen != today_eastern()

    async def _apply_splits(self) -> None:
        """Restate holdings that split: shares, prices, stops and watched levels.

        Without it a 4:1 split reads as a 75% fall: the stop would sell a quarter
        of the shares and leave the rest unrecorded.
        """
        if self._splits is None or not self._splits_unknown():
            return
        today = today_eastern()
        # A name opened today was bought at today's prices.
        held = {
            p.symbol: p
            for p in await self.positions()
            if p.opened_at.astimezone(MARKET_TZ).date() < today
        }
        if held:
            since = min(min(map(_priced_as_of, held.values())), today - SPLIT_SHARES_LATE)
            try:
                found = await self._splits(list(held), start=since + timedelta(days=1), end=today)
            except Exception as exc:  # noqa: BLE001 -- asked again on the next pass
                logger.warning("%s: today's splits could not be read: %r", self.book, exc)
                return
            self._recent_splits, self._recent_read = found, today
            for p in held.values():
                if _priced_as_of(p) >= today:
                    continue
                ratio = 1.0
                for split in found:
                    if split.symbol == p.symbol and _priced_as_of(p) < split.ex_date <= today:
                        ratio *= split.ratio
                p.splits_through = today
                await self._restate(p, ratio)
        self._splits_seen = today

    def _on_the_way(self, at_broker: list[Position], ours: list[AgentPosition]) -> dict[str, float]:
        """Shares of ours that a split made and the broker has not entered yet, by symbol
        (below 0 after a reverse split). Only where the split explains the whole difference:
        any other is drift."""
        theirs = {p.symbol: float(p.qty) for p in at_broker}
        out = {}
        for p in ours:
            opened = p.opened_at.astimezone(MARKET_TZ).date()
            ratio = 1.0
            for split in self._recent_splits:
                if split.symbol == p.symbol and opened < split.ex_date <= _priced_as_of(p):
                    ratio *= split.ratio
            has = theirs.get(p.symbol, 0.0)
            missing = p.quantity - has
            if ratio == 1.0 or has <= QTY_TOLERANCE or abs(missing) <= QTY_TOLERANCE:
                continue
            if abs(has * ratio - p.quantity) <= QTY_TOLERANCE * max(1.0, ratio):
                out[p.symbol] = missing
        return out

    async def _worth_on_the_way(
        self, at_broker: list[Position], ours: list[AgentPosition]
    ) -> float:
        """What the broker's equity leaves out (or counts twice) while a split is unfinished:
        without it a split reads as a loss, in the score and to the drawdown breaker."""
        theirs = {p.symbol: float(p.qty) for p in at_broker}
        odd = [
            p.symbol for p in ours if abs(p.quantity - theirs.get(p.symbol, 0.0)) > QTY_TOLERANCE
        ]
        today = today_eastern()
        if odd and self._splits is not None and self._recent_read != today:  # no pass yet today
            try:
                self._recent_splits = await self._splits(
                    odd, start=today - SPLIT_SHARES_LATE, end=today
                )
                self._recent_read = today
            except Exception as exc:  # noqa: BLE001 -- the broker's own figure stands
                logger.warning("%s: recent splits could not be read: %r", self.book, exc)
        prices = {p.symbol: p.current_price for p in at_broker}
        return sum(n * prices[s] for s, n in self._on_the_way(at_broker, ours).items())

    async def _restate(self, p: AgentPosition, ratio: float) -> None:
        if ratio == 1.0:
            await self._save(p)
            return
        p.quantity *= ratio
        p.entry_price /= ratio
        p.initial_stop = round(p.initial_stop / ratio, 2)
        p.stop_loss = round(p.stop_loss / ratio, 2)
        p.high_water /= ratio
        if p.target_price:
            p.target_price = round(p.target_price / ratio, 2)
        async with AsyncSession(self.engine, expire_on_commit=False) as session:
            session.add(p)
            await session.execute(
                text(
                    "UPDATE agent_watches SET level = level / :r WHERE book = :b AND symbol = :s "
                    "AND ended_at IS NULL AND level IS NOT NULL"
                ),
                {"r": ratio, "b": self.book, "s": p.symbol},
            )
            await session.commit()
        await self._say(
            "agent.split",
            f"{p.symbol} split {ratio:g} for 1: now {p.quantity:g} shares, "
            f"stop ${p.stop_loss:,.2f}",
        )

    async def _sell_what_is_no_longer_halal(self) -> None:
        """Once per new screen. A stale or missing screen stops buys, not holdings."""
        today = today_eastern()
        as_of = await strict.newest_screen(self.engine, on_or_before=today)
        if as_of is None or as_of == self._screen_seen or today - as_of > strict.MAX_SCREEN_AGE:
            return
        for p in await self.positions():
            verdict = await strict.verdict(self.engine, p.symbol, today=today)
            if not verdict.halal and not await self._sell_by_rule(
                p, "not_halal", verdict.reason, p.entry_price
            ):
                return  # tried again on the next tick
        self._screen_seen = as_of

    async def _sell_by_rule(self, p: AgentPosition, kind: str, why: str, price: float) -> bool:
        """A sale no one asked for. One that fails must not stop the others."""
        try:
            await self._close(p, kind, why, price, None)
        except Refused as exc:
            logger.error("%s: %s not sold (%s): %s", self.book, p.symbol, kind, exc)
            await self._say("agent.sale_failed", f"{p.symbol} not sold ({why}): {exc}")
            return False
        return True

    async def end_day(self) -> None:
        """Close the day's books: ending equity, realised result, trades."""
        account = await self.broker.get_account_info()
        equity = account.effective_equity + await self._worth_on_the_way(
            await self.broker.get_all_positions(), await self.positions()
        )
        async with self.engine.connect() as conn:
            row = (
                await conn.execute(
                    text(
                        "SELECT count(*) AS n, coalesce(sum((o.filled_price - p.entry_price) "
                        "* o.filled_quantity), 0) AS pnl FROM agent_orders o "
                        "JOIN agent_positions p ON p.id = o.position_id "
                        "WHERE o.book = :b AND o.side = 'sell' AND o.filled_quantity > 0 "
                        "AND o.submitted_at >= :t"
                    ),
                    {"b": self.book, "t": trading_day_start_utc(today_eastern())},
                )
            ).one()
        await self._pnl.end_day(equity, float(row.pnl), int(row.n))

    async def due_watches(self) -> list[AgentWatch]:
        """Watches that have come true, marked so; expired ones are ended."""
        today = today_eastern()
        fired: list[AgentWatch] = []
        async with AsyncSession(self.engine, expire_on_commit=False) as session:
            watches = list(
                (
                    await session.execute(
                        select(AgentWatch)
                        .where(AgentWatch.book == self.book)
                        .where(col(AgentWatch.ended_at).is_(None))
                    )
                ).scalars()
            )
            if not watches:
                return []
            priced = sorted({w.symbol for w in watches if w.kind.startswith("price")})
            payload = await self.broker.get_stock_snapshot(",".join(priced)) if priced else {}
            now = datetime.now(UTC)
            for w in watches:
                if await self._came_true(session, w, payload or {}, today):
                    w.fired_at = w.ended_at = now
                    fired.append(w)
                elif w.due < today:
                    w.ended_at = now
                session.add(w)
            await session.commit()
        return fired

    async def what_happened(self, w: AgentWatch) -> str:
        """A watch that came true, in words, with the price now or the filing itself."""
        level = f" ${w.level:,.2f}" if w.level is not None else ""
        now = ""
        if w.kind == "filing":
            async with self.engine.connect() as conn:
                filed = (
                    await conn.execute(
                        text(
                            "SELECT kind, published_at, payload->'items' AS items FROM events "
                            "WHERE symbol = ANY(:s) AND published_at > :t "
                            "AND kind IN ('8-k', '10-q', '10-k') ORDER BY published_at LIMIT 1"
                        ),
                        {"s": await self._filed_under(w.symbol), "t": w.created_at},
                    )
                ).first()
            if filed is not None:
                items = f" item {', '.join(filed.items)}" if filed.items else ""
                now = (
                    f": {filed.kind.upper()}{items}, "
                    f"{filed.published_at.astimezone(MARKET_TZ):%a %d %b %H:%M} New York"
                )
        else:
            try:
                now = f": it is at ${await self.price(w.symbol):,.2f} now"
            except Exception as exc:  # noqa: BLE001 -- the news of the watch goes out without it
                logger.warning("%s: no price for a fired watch on %s: %r", self.book, w.symbol, exc)
        return f"{w.symbol} {w.kind}{level}{now} ({w.note})"

    async def _filed_under(self, symbol: str) -> list[str]:
        """The tickers a company's filings may be stored under: a second share class's are
        under the first's. Asked every tick for every filing watch, so looked up once a day."""
        today = today_eastern()
        if (known := self._tickers.get(symbol)) and known[0] == today:
            return known[1]
        async with self.engine.connect() as conn:
            rows = await conn.execute(
                text(
                    "SELECT DISTINCT symbol FROM halal_screen_current WHERE cik IN ("
                    "SELECT cik FROM halal_screen_current WHERE symbol = :s "
                    "AND cik IS NOT NULL ORDER BY as_of DESC LIMIT 1)"
                ),
                {"s": symbol},
            )
            found = sorted({symbol, *(r.symbol for r in rows)})
        self._tickers[symbol] = (today, found)
        return found

    async def _came_true(
        self, session: AsyncSession, w: AgentWatch, payload: Any, today: date
    ) -> bool:
        if w.kind == "on_date":
            return w.due <= today
        if w.kind == "filing":
            found = await session.execute(
                text(
                    "SELECT 1 FROM events WHERE symbol = ANY(:s) AND published_at > :t "
                    "AND kind IN ('8-k', '10-q', '10-k') LIMIT 1"
                ),
                {"s": await self._filed_under(w.symbol), "t": w.created_at},
            )
            return found.first() is not None
        snap = parse_snapshot(payload, w.symbol)
        price = snap and (snap.last_trade or snap.daily_close)
        if not price or w.level is None:
            return False
        return price >= w.level if w.kind == "price_above" else price <= w.level

    # ── gates ─────────────────────────────────────────────────────

    async def _check_drawdown(self, equity: float) -> None:
        state, tripped_now = await drawdown.check(
            self.engine, self.book, equity=equity, max_drawdown_pct=self.limits.max_drawdown_pct
        )
        if tripped_now:
            await self._say("agent.drawdown", f"buying stopped: {state.reason}")
        if state.tripped:
            raise Refused(f"the drawdown breaker is tripped: {state.reason}")

    async def _check_traded_enough(self, symbol: str) -> None:
        async with self.engine.connect() as conn:
            dollars = (
                await conn.execute(
                    text(
                        "SELECT avg(close * volume) FROM (SELECT close, volume FROM daily_bars "
                        "WHERE symbol = :s AND adjustment = 'raw' ORDER BY day DESC LIMIT 20) x"
                    ),
                    {"s": symbol},
                )
            ).scalar()
        if not dollars or dollars < self.limits.min_dollar_volume:
            raise Refused(
                f"{symbol} trades ${(dollars or 0) / 1e6:.1f}M a day, under the "
                f"${self.limits.min_dollar_volume / 1e6:.0f}M minimum"
            )

    def _compare(self, at_broker: list[Position], ours: list[AgentPosition]) -> list[str]:
        late = self._on_the_way(at_broker, ours)
        theirs = {
            p.symbol: float(p.qty) + late.get(p.symbol, 0.0)
            for p in at_broker
            if abs(float(p.qty)) > QTY_TOLERANCE
        }
        mine = {p.symbol: p.quantity for p in ours}
        self.drift = [
            f"{s}: broker {theirs.get(s, 0.0):g}, record {mine.get(s, 0.0):g}"
            for s in sorted(theirs.keys() | mine.keys())
            if abs(theirs.get(s, 0.0) - mine.get(s, 0.0)) > QTY_TOLERANCE
        ]
        return self.drift

    # ── orders: write, send, book ─────────────────────────────────

    async def _intend(
        self,
        symbol: str,
        side: str,
        quantity: float,
        price: float,
        session_id: int | None,
        position_id: int | None,
        detail: dict[str, Any],
    ) -> AgentOrder:
        order = AgentOrder(
            book=self.book,
            session_id=session_id,
            position_id=position_id,
            client_order_id=f"{self.book}-{uuid.uuid4().hex}",
            submitted_at=datetime.now(UTC),
            symbol=symbol,
            side=side,
            quantity=quantity,
            est_price=price,
            status=INTENDED,
            detail=detail,
        )
        await self._save(order)
        return order

    async def _send(self, order: AgentOrder) -> FillResult:
        """Place it and wait for the outcome; what cannot be settled stays ``unresolved``."""
        try:
            response = await self.broker.place_order(
                order.symbol, order.side, order.quantity, client_order_id=order.client_order_id
            )
        except Exception as exc:  # it may or may not have arrived: recover() asks
            logger.exception("%s: %s %s not confirmed", self.book, order.side, order.symbol)
            order.status = UNRESOLVED
            order.detail = {**(order.detail or {}), "error": repr(exc)[:300]}
            await self._save(order)
            raise Refused(
                f"the order's outcome is unknown ({exc!r:.100}); do not repeat it"
            ) from exc
        broker_id = extract_order_id(response)
        if not broker_id:
            order.status = "refused"
            order.detail = {**(order.detail or {}), "refusal": str(response)[:500]}
            await self._save(order)
            raise Refused(f"the broker refused it: {str(response)[:300]}")
        order.broker_order_id = broker_id
        fill = await self._settle(order, self._fill_timeout)
        if fill.status in ("pending", "partially_filled"):
            # Nothing is left working: what did not fill now is not wanted later.
            await self.broker.cancel_order(order.symbol, broker_id)
            fill = await self._settle(order, self._fill_timeout / 3)
        order.status = UNRESOLVED if fill.status == "pending" else fill.status
        order.filled_quantity = fill.filled_quantity
        order.filled_price = fill.filled_price
        if order.status == UNRESOLVED or not (fill.filled_quantity > 0 and fill.filled_price):
            await self._save(order)
        # A fill is saved by _book_buy or _book_sell, with the holding it changes:
        # saved here first, a crash in between would leave shares without a record.
        return fill

    async def _settle(self, order: AgentOrder, timeout: float) -> FillResult:
        broker_id = str(order.broker_order_id)
        return await confirm_alpaca(
            lambda: self.broker.get_order_by_id(broker_id),
            order_id=broker_id,
            submitted_at=order.submitted_at,
            timeout=timeout,
            interval=min(1.0, timeout / 5) if timeout else 0.0,
        )

    async def _book_buy(self, order: AgentOrder, fill: FillResult) -> AgentPosition | None:
        if not (fill.filled_quantity > 0 and fill.filled_price):
            return None
        d = order.detail or {}
        position = AgentPosition(
            book=self.book,
            symbol=order.symbol,
            sector=d.get("sector"),
            opened_at=datetime.now(UTC),
            opened_session=order.session_id,
            quantity=fill.filled_quantity,
            entry_price=fill.filled_price,
            initial_stop=d["stop"],
            stop_loss=d["stop"],
            target_price=d.get("target"),
            review_on=date.fromisoformat(d["review_on"]),
            thesis=d["thesis"],
            invalidation=d["invalidation"],
            high_water=fill.filled_price,
            screen_as_of=date.fromisoformat(d["screen_as_of"]),
        )
        async with AsyncSession(self.engine, expire_on_commit=False) as session:
            session.add(position)
            await session.flush()
            order.position_id = position.id
            session.add(order)
            if position.target_price:
                session.add(
                    AgentWatch(
                        book=self.book,
                        session_id=order.session_id,
                        created_at=position.opened_at,
                        symbol=position.symbol,
                        kind="price_above",
                        level=position.target_price,
                        due=position.review_on + TARGET_WATCHED_PAST_REVIEW,
                        note=TARGET_NOTE,
                    )
                )
            await session.commit()
        return position

    async def _close(
        self,
        position: AgentPosition,
        kind: str,
        reason: str,
        price: float,
        session_id: int | None,
    ) -> dict[str, Any]:
        order = await self._intend(
            position.symbol,
            "sell",
            position.quantity,
            price,
            session_id,
            position.id,
            {"kind": kind, "reason": reason},
        )
        fill = await self._send(order)
        return await self._book_sell(position, order, fill)

    async def _book_sell(
        self, position: AgentPosition, order: AgentOrder, fill: FillResult
    ) -> dict[str, Any]:
        if not (fill.filled_quantity > 0 and fill.filled_price):
            raise Refused(f"the sale of {position.symbol} did not fill ({fill.status})")
        left = position.quantity - fill.filled_quantity
        if left > QTY_TOLERANCE:
            # The rest stays held, under its stop. The sold part is in agent_orders.
            position.quantity = left
            await self._save(position, order)
            return {"sold": position.symbol, "shares": fill.filled_quantity, "still_held": left}
        d = order.detail or {}
        position.closed_at = datetime.now(UTC)
        position.closed_session = order.session_id
        position.exit_price = fill.filled_price
        position.exit_kind = d.get("kind")
        position.exit_reason = d.get("reason")
        await self._save(position, order)
        async with self.engine.begin() as conn:
            await conn.execute(
                text(
                    "UPDATE agent_watches SET ended_at = now() WHERE book = :b AND symbol = :s "
                    "AND note = :n AND ended_at IS NULL"
                ),
                {"b": self.book, "s": position.symbol, "n": TARGET_NOTE},
            )
        result = fill.filled_price / position.entry_price - 1
        await self._say(
            "agent.sell",
            f"sold {position.symbol} at ${fill.filled_price:,.2f} ({result:+.1%}, "
            f"{position.exit_kind}): {position.exit_reason}",
        )
        return {
            "sold": position.symbol,
            "shares": position.quantity,
            "price": round(fill.filled_price, 2),
            "result_pct": round(100 * result, 2),
            "result_dollars": round(
                (fill.filled_price - position.entry_price) * position.quantity, 2
            ),
        }

    async def _book_stop(
        self, position: AgentPosition, broker_id: str, price: float, quantity: float
    ) -> None:
        """A resting stop that filled at the broker, entered as any other sale."""
        order = await self._intend(
            position.symbol,
            "sell",
            quantity,
            position.stop_loss,
            None,
            position.id,
            {"kind": "stop", "reason": f"stop ${position.stop_loss:.2f} filled at the broker"},
        )
        order.status, order.broker_order_id = "filled", broker_id
        order.filled_quantity, order.filled_price = quantity, price
        now = datetime.now(UTC)
        fill = FillResult("filled", broker_id, quantity, price, now, now, {})
        await self._book_sell(position, order, fill)

    async def _stuck_orders(self) -> list[AgentOrder]:
        async with AsyncSession(self.engine, expire_on_commit=False) as session:
            rows = await session.execute(
                select(AgentOrder)
                .where(AgentOrder.book == self.book)
                .where(col(AgentOrder.status).in_((INTENDED, UNRESOLVED)))
            )
            return list(rows.scalars())

    async def _recover(self) -> None:
        """Ask the broker what became of orders whose outcome we never learned."""
        for order in await self._stuck_orders():
            if order.status == INTENDED and datetime.now(UTC) - order.submitted_at < STUCK_AFTER:
                continue
            found = await self.broker.get_order_by_client_id(order.client_order_id)
            if found is None:
                order.status = "never_sent"
                await self._save(order)
                continue
            order.broker_order_id = str(found["id"])
            fill = await self._settle(order, 0)
            if fill.status in ("pending", "partially_filled"):
                await self.broker.cancel_order(order.symbol, order.broker_order_id)
                continue  # final by the next tick
            order.status = fill.status
            order.filled_quantity, order.filled_price = fill.filled_quantity, fill.filled_price
            logger.warning(
                "%s: recovered %s %s: %s", self.book, order.side, order.symbol, fill.status
            )
            held = {p.id: p for p in await self.positions()}
            if not (fill.filled_quantity > 0 and fill.filled_price):
                await self._save(order)
            elif order.side == "buy":
                await self._book_buy(order, fill)
            elif (p := held.get(order.position_id)) is not None:
                await self._book_sell(p, order, fill)
            else:
                await self._save(order)

    async def _record_refusal(
        self, symbol: str, order: BuyOrder, session_id: int | None, why: str
    ) -> None:
        await self._save(
            AgentOrder(
                book=self.book,
                session_id=session_id,
                client_order_id=f"{self.book}-no-{uuid.uuid4().hex}",
                submitted_at=datetime.now(UTC),
                symbol=symbol,
                side="buy",
                quantity=0.0,
                est_price=0.0,
                status="refused",
                detail={"refusal": why, "thesis": order.thesis, "weight_pct": order.weight_pct},
            )
        )

    async def _save(self, *rows: Any) -> None:
        async with AsyncSession(self.engine, expire_on_commit=False) as session:
            session.add_all(rows)
            await session.commit()

    async def _say(self, kind: str, message: str) -> None:
        logger.info("%s: %s", self.book, message)
        if self._tell is not None:
            await self._tell(kind, message)
