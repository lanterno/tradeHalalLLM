"""The agent's legs: the orders it can ask desk.py for, and what can wake it."""

from __future__ import annotations

from datetime import UTC, date, datetime, timedelta
from typing import Any, Final

from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncSession
from sqlmodel import col, select

from halal_trader.agent.desk import BuyOrder, Desk
from halal_trader.agent.reins import Refused
from halal_trader.agent.toolbox import AgentTool, ToolError, define, integer, number, string
from halal_trader.agent.worlds import in_world
from halal_trader.db.models import AgentWatch
from halal_trader.halal import strict
from halal_trader.market_hours import today_eastern

MAX_WATCHES: Final = 12
EXIT_KINDS: Final = ("thesis_broken", "target_reached", "better_use", "risk")
WATCH_KINDS: Final = ("price_above", "price_below", "on_date", "filing")


class Act:
    """One session's order tools. ``summary`` is set once the model finishes."""

    def __init__(self, desk: Desk, session_id: int, *, world: int = 0) -> None:
        self._desk = desk
        self._world = world
        self._session_id = session_id
        self.summary: str | None = None

    def tools(self) -> list[AgentTool]:
        limits = self._desk.limits
        return [
            define(
                "buy",
                "Buy a stock at the market now. Code checks the halal screen and every limit, "
                "and sets the size: the smallest of your weight and the limits. The stop is "
                "enforced by code. A target is watched for you: you are woken when the price "
                "reaches it. Refusals say why.",
                self.buy,
                symbol=string("Ticker."),
                weight_pct=number(
                    f"Share of equity wanted, up to {100 * limits.max_position_pct:g}."
                ),
                stop_price=number(
                    f"{100 * limits.min_stop_distance:g} to {100 * limits.max_stop_distance:g}% "
                    "below the price, where the thesis would be wrong."
                ),
                target_price=number("Where you expect to sell, or null.", nullable=True),
                review_in_days=integer("Calendar days until you must look at it again."),
                thesis=string("Why it should beat the average halal stock, in two sentences."),
                invalidation=string("What you would see if the thesis were wrong."),
            ),
            define(
                "close_position",
                "Sell all of a holding at the market now.",
                self.close_position,
                symbol=string("Ticker."),
                kind=string("What this exit is.", EXIT_KINDS),
                reason=string("What changed since you bought it."),
            ),
            define(
                "raise_stop",
                "Move a holding's stop up. A stop never goes down.",
                self.raise_stop,
                symbol=string("Ticker."),
                stop_price=number("The new stop."),
            ),
            define(
                "watch",
                "Ask to be woken: when a price is crossed, on a date, or when a company files "
                "with the SEC (EDGAR is read each evening and again before each session). The "
                "targets of what you hold are watched already. At most "
                f"{MAX_WATCHES} watches, those targets among them, and "
                f"{limits.max_wakes_per_day} wake-ups a day; what happens beyond that is told "
                "to you at your next session.",
                self.watch,
                symbol=string("Ticker."),
                kind=string("What to watch for.", WATCH_KINDS),
                level=number("The price, for the price kinds; else null.", nullable=True),
                days=integer("On which day from now (on_date), else for how many days, 1 to 60."),
                note=string("What you want to do if it happens."),
            ),
            define(
                "cancel_watch",
                "Stop watching for something.",
                self.cancel_watch,
                watch_id=integer("Its id."),
            ),
            define(
                "finish",
                "End this session. Call it once, last.",
                self.finish,
                summary=string(
                    "What you did and why, and what you are waiting for, in under 120 words. "
                    "You will read it next time."
                ),
            ),
        ]

    async def buy(self, args: dict[str, Any]) -> str:
        if not in_world(self._world, str(args["symbol"])):
            raise ToolError(
                f"not bought: {args['symbol']} is not among the stocks this book trades"
            )
        try:
            result = await self._desk.buy(
                BuyOrder(
                    symbol=str(args["symbol"]),
                    weight_pct=float(args["weight_pct"]),
                    stop_price=float(args["stop_price"]),
                    target_price=(
                        float(args["target_price"]) if args["target_price"] is not None else None
                    ),
                    review_in_days=int(args["review_in_days"]),
                    thesis=str(args["thesis"]),
                    invalidation=str(args["invalidation"]),
                ),
                session_id=self._session_id,
            )
        except Refused as exc:
            raise ToolError(f"not bought: {exc}") from exc
        return _lines(result)

    async def close_position(self, args: dict[str, Any]) -> str:
        if args["kind"] not in EXIT_KINDS:
            raise ToolError(f"kind is one of {', '.join(EXIT_KINDS)}")
        try:
            result = await self._desk.close(
                str(args["symbol"]),
                kind=str(args["kind"]),
                reason=str(args["reason"]),
                session_id=self._session_id,
            )
        except Refused as exc:
            raise ToolError(f"not sold: {exc}") from exc
        return _lines(result)

    async def raise_stop(self, args: dict[str, Any]) -> str:
        try:
            result = await self._desk.raise_stop(str(args["symbol"]), float(args["stop_price"]))
        except Refused as exc:
            raise ToolError(f"stop not moved: {exc}") from exc
        return _lines(result)

    async def watch(self, args: dict[str, Any]) -> str:
        kind, level = str(args["kind"]), args["level"]
        symbol = str(args["symbol"]).upper().strip()
        if kind not in WATCH_KINDS:
            raise ToolError(f"kind is one of {', '.join(WATCH_KINDS)}")
        if kind.startswith("price") != (level is not None):
            raise ToolError("a price watch needs a level, and the others take null")
        today = today_eastern()
        # A stock it may not buy is not worth being woken for, unless it is held.
        held = {p.symbol for p in await self._desk.positions()}
        verdict = await strict.verdict(self._desk.engine, symbol, today=today)
        if symbol not in held and not verdict.halal:
            raise ToolError(f"not watched: {verdict.reason}")
        if kind.startswith("price"):
            price = await self._desk.price(symbol)
            if (kind == "price_above") == (price >= float(level)):
                raise ToolError(f"already true: {symbol} is at ${price:.2f}")
        days = max(1, min(60, int(args["days"])))
        due = today + timedelta(days=days)
        async with AsyncSession(self._desk.engine, expire_on_commit=False) as session:
            open_now = list(
                (
                    await session.execute(
                        select(AgentWatch)
                        .where(col(AgentWatch.book) == self._desk.book)
                        .where(col(AgentWatch.ended_at).is_(None))
                        .order_by(col(AgentWatch.id))
                    )
                ).scalars()
            )
            asked = _same(symbol, kind, level, due)
            for w in open_now:
                if _same(w.symbol, w.kind, w.level, w.due) == asked:
                    if due > w.due:
                        w.due = due
                        session.add(w)
                        await session.commit()
                    note = f" ({w.note})" if w.note else ""
                    return f"already watched: watch {w.id}{note}, until {w.due}"
            # Copies set before copies were refused take no place of their own.
            if len({_same(w.symbol, w.kind, w.level, w.due) for w in open_now}) >= MAX_WATCHES:
                raise ToolError(f"{MAX_WATCHES} watches are open, the most allowed; cancel one")
            row = AgentWatch(
                book=self._desk.book,
                session_id=self._session_id,
                created_at=datetime.now(UTC),
                symbol=symbol,
                kind=kind,
                level=float(level) if level is not None else None,
                due=due,
                note=str(args["note"])[:500],
            )
            session.add(row)
            await session.commit()
            return f"watching {symbol} (watch {row.id}) until {row.due}"

    async def cancel_watch(self, args: dict[str, Any]) -> str:
        async with self._desk.engine.begin() as conn:
            done = await conn.execute(
                text(
                    "UPDATE agent_watches SET ended_at = now() "
                    "WHERE id = :i AND book = :b AND ended_at IS NULL"
                ),
                {"i": int(args["watch_id"]), "b": self._desk.book},
            )
        if not done.rowcount:
            raise ToolError("no such open watch")
        return "cancelled"

    async def finish(self, args: dict[str, Any]) -> str:
        self.summary = str(args["summary"]).strip()
        return "finished"


def _same(symbol: str, kind: str, level: float | None, due: date) -> tuple[Any, ...]:
    """What makes two watches one: how long they last does not, except for a date."""
    return (
        symbol,
        kind,
        round(float(level), 2) if level is not None else None,
        due if kind == "on_date" else None,
    )


def _lines(result: dict[str, Any]) -> str:
    return "\n".join(f"{k}: {v}" for k, v in result.items())
