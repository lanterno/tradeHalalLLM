"""Is the agent worth having? Its book against the twin's, SPUS, SPY and the core.

Everything is measured over the same closes, from the agent's first day. The
twin runs the same prompt, limits and orders without the research tools, so the
gap between the two is what the tools are worth. Neither book is paid dividends
by its (paper) broker, while the index funds' returns include theirs.

A gap means little for months: ``enough_days`` says when to start reading it.
``pairs`` sets every agent against its own twin over the same days. Five gaps of
one sign say more than one pair can, but all ten books live through one market.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from typing import Any, Final

from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncEngine

from halal_trader.portfolio.core_account import (
    AGENT,
    AGENT_BOOKS,
    AGENT_PAIRS,
    AGENT_TWIN,
    CORE_PAPER,
)

INDEXES: Final = ("SPUS", "SPY")
ENOUGH_DAYS: Final = 120  # half a year of sessions


@dataclass(frozen=True, slots=True)
class Line:
    name: str
    return_pct: float
    worst_fall_pct: float  # from a close to a later, lower one


@dataclass(frozen=True, slots=True)
class Trades:
    book: str
    closed: int
    won: int
    mean_pct: float | None
    open: int
    sessions: int
    failed_sessions: int
    cost_usd: float


@dataclass(frozen=True, slots=True)
class Pairs:
    """Each agent's return less its twin's, in points, over the days all of them have."""

    since: date
    days: int
    gaps: list[float]

    @property
    def mean(self) -> float:
        return round(sum(self.gaps) / len(self.gaps), 2)

    @property
    def ahead(self) -> int:
        return sum(g > 0 for g in self.gaps)


@dataclass(frozen=True, slots=True)
class Score:
    since: date | None
    days: int
    lines: list[Line]
    trades: list[Trades]
    tools: dict[str, int]  # how often the agent used each
    pairs: Pairs | None  # once there is more than one pair

    @property
    def enough_days(self) -> bool:
        return self.days >= ENOUGH_DAYS


def line(name: str, values: list[float]) -> Line:
    peak, worst = values[0], 0.0
    for v in values:
        peak = max(peak, v)
        worst = min(worst, v / peak - 1)
    return Line(name, round(100 * (values[-1] / values[0] - 1), 2), round(100 * worst, 2))


def compare(books: dict[str, dict[date, tuple[float, float]]]) -> Pairs | None:
    """``books``: each book's days, as (equity the day is measured from, at its close)."""
    pairs = [(books[a], books[b]) for a, b in AGENT_PAIRS if a in books and b in books]
    if len(pairs) < 2:
        return None
    common = sorted(set.intersection(*(set(book) for pair in pairs for book in pair)))
    if not common:
        return None

    def gained(book: dict[date, tuple[float, float]]) -> float:
        return 100 * (book[common[-1]][1] / book[common[0]][0] - 1)

    return Pairs(common[0], len(common), [round(gained(a) - gained(b), 2) for a, b in pairs])


async def score(engine: AsyncEngine) -> Score:
    async with engine.connect() as conn:

        async def rows(sql: str, **params: Any) -> list[Any]:
            return list((await conn.execute(text(sql), params)).all())

        book_days: dict[str, dict[date, tuple[float, float]]] = {}
        for r in await rows(
            "SELECT account, date::date AS day, starting_equity AS a, ending_equity AS z "
            "FROM daily_pnl WHERE account = ANY(:b) AND ending_equity IS NOT NULL ORDER BY date",
            b=[*AGENT_BOOKS, CORE_PAPER],
        ):
            book_days.setdefault(r.account, {})[r.day] = (float(r.a), float(r.z))
        agent = book_days.get(AGENT, {})
        days = sorted(agent)
        lines: list[Line] = []
        if days:
            lines.append(line(AGENT, [agent[days[0]][0], *(agent[d][1] for d in days)]))
            twin = {d: v for d, v in book_days.get(AGENT_TWIN, {}).items() if d >= days[0]}
            if twin:
                first = min(twin)
                lines.append(
                    line(AGENT_TWIN, [twin[first][0], *(twin[d][1] for d in sorted(twin))])
                )
            core = await rows(
                "SELECT equity FROM broker_equity WHERE account = :a AND equity > 0 "
                "AND day >= (SELECT max(day) FROM broker_equity WHERE account = :a AND day < :d) "
                "AND day <= :z ORDER BY day",
                a=CORE_PAPER,
                d=days[0],
                z=days[-1],
            )
            if core:
                lines.append(line(CORE_PAPER, [float(r.equity) for r in core]))
            for symbol in INDEXES:
                closes = await rows(
                    "SELECT close FROM daily_bars WHERE symbol = :s AND adjustment = 'all' "
                    "AND day >= (SELECT max(day) FROM daily_bars WHERE symbol = :s "
                    "AND adjustment = 'all' AND day < :d) AND day <= :z ORDER BY day",
                    s=symbol,
                    d=days[0],
                    z=days[-1],
                )
                if closes:
                    lines.append(line(symbol, [float(r.close) for r in closes]))

        trades = []
        for book in AGENT_BOOKS:
            [p] = await rows(
                "SELECT count(*) FILTER (WHERE closed_at IS NOT NULL) AS closed, "
                "count(*) FILTER (WHERE exit_price > entry_price) AS won, "
                "avg(exit_price / entry_price - 1) AS mean, "
                "count(*) FILTER (WHERE closed_at IS NULL) AS open "
                "FROM agent_positions WHERE book = :b",
                b=book,
            )
            [s] = await rows(
                "SELECT count(*) AS n, count(*) FILTER (WHERE status = 'failed') AS failed, "
                "coalesce(sum(cost_usd), 0) AS cost FROM agent_sessions WHERE book = :b",
                b=book,
            )
            trades.append(
                Trades(
                    book,
                    p.closed,
                    p.won,
                    None if p.mean is None else round(100 * float(p.mean), 2),
                    p.open,
                    s.n,
                    s.failed,
                    round(float(s.cost), 2),
                )
            )
        tools = {
            r.tool: r.n
            for r in await rows(
                "SELECT t.tool, count(*) AS n FROM agent_steps t "
                "JOIN agent_sessions s ON s.id = t.session_id "
                "WHERE s.book = :b AND t.tool IS NOT NULL GROUP BY t.tool ORDER BY n DESC",
                b=AGENT,
            )
        }
    return Score(days[0] if days else None, len(days), lines, trades, tools, compare(book_days))
