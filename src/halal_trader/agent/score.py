"""Is the agent worth having? Its book against the twin's, SPUS, SPY and the core.

A pair runs the same prompt, limits and orders; only the agent can look things
up, live prices included. The gap between the two is what the tools are worth.
``pairs`` sets every agent against its own twin from the first day all ten books
sat down: the copies' books were opened a day before their first session, and
that day is nobody's result. Five gaps of one sign say more than one pair can,
but all ten books live through one market.

What the figures are and are not:

* **Cash.** The limits on risk keep a book from being fully invested, and SPUS
  always is. So beside the plain return each book has its invested share, the
  return on the money it had at work, and SPUS held in the share the book held
  at the close before. The last is the fair race for the picks; the plain one is
  the race the operator cares about. The share at the close before gives SPUS
  nothing on a day the book buys, though the book's own result that day counts;
  ``spus_with_buys_pct`` counts the day's buys from the morning, which gives SPUS
  too much. The fair figure lies between them, and a gap no wider than that is
  not skill.
* **The start.** SPUS is counted from the close before a book's first day, and
  no book could buy before 10:20. ``from_open_pct`` leaves that night out.
* **Dividends.** The index funds' returns count theirs, and ``price_pct`` does
  not. Alpaca's paper accounts credit some dividends, late, and miss most (17 of
  the core's 22 by 24 December 2026); the simulated books are credited none.
  ``terms`` says what each book is owed.
* **Fills.** The first agent trades on Alpaca's paper account and pays more for
  an order than the simulated books do, its own twin included. ``terms`` prices
  both books' orders at the whole market's average in the minute of each. The
  other four pairs are simulated on both sides, and even.

A gap means little for months: ``enough_days`` says when to start reading it.
Once the inputs are repaired (core/repair.py) everything is shown for all days,
and for the days before and after apart. A holding bought before the repair and
kept past it counts in the book's days after it; ``trades`` go by their buy.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from typing import Any, Final

from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncEngine

from halal_trader.core.repair import Period, Repair, repair
from halal_trader.market_hours import MARKET_TZ
from halal_trader.portfolio.core_account import AGENT, AGENT_BOOKS, AGENT_PAIRS, CORE_PAPER

HALAL: Final = "SPUS"
INDEXES: Final = (HALAL, "SPY")
ENOUGH_DAYS: Final = 120  # half a year of sessions

# A book's days: the equity each is measured from (the close before), and its close.
Days = dict[date, tuple[float, float]]


@dataclass(frozen=True, slots=True)
class Line:
    name: str
    return_pct: float
    worst_fall_pct: float  # from a close to a later, lower one


@dataclass(frozen=True, slots=True)
class Index:
    """An index fund from the close before the period's first day."""

    name: str
    return_pct: float  # dividends counted
    price_pct: float | None  # without them
    from_open_pct: float | None  # from the first day's open, dividends counted
    worst_fall_pct: float


@dataclass(frozen=True, slots=True)
class Book:
    """One book over its own days of the period, from the first it sat down."""

    name: str
    since: date
    days: int
    return_pct: float
    worst_fall_pct: float
    invested_pct: float  # the mean share of its equity in stocks, at the closes
    on_invested_pct: float | None  # the return on the money at work, day by day
    spus_pct: float | None  # SPUS over the same days
    spus_as_invested_pct: float | None  # SPUS in the share the book held the close before
    spus_with_buys_pct: float | None  # the same, with each day's buys held from its morning


@dataclass(frozen=True, slots=True)
class Trades:
    """A book's trades bought in the period, and the sessions held in it."""

    book: str
    closed: int
    won: int
    mean_pct: float | None
    open: int
    sessions: int
    failed_sessions: int
    cost_usd: float
    prompts: tuple[str, ...]  # the prompt versions it ran on, oldest first


@dataclass(frozen=True, slots=True)
class Pairs:
    """Each agent's return less its twin's, in points, over the days all of them sat."""

    since: date
    through: date
    days: int
    gaps: list[float]

    @property
    def mean(self) -> float:
        return round(sum(self.gaps) / len(self.gaps), 2)

    @property
    def ahead(self) -> int:
        return sum(g > 0 for g in self.gaps)


@dataclass(frozen=True, slots=True)
class Part:
    """The whole record, or its days before or after the repair of the inputs."""

    name: str  # all | before | after
    since: date
    through: date
    days: int
    books: list[Book]
    core: Line | None
    indexes: list[Index]
    trades: list[Trades]
    pairs: Pairs | None  # once there is more than one pair


@dataclass(frozen=True, slots=True)
class Score:
    since: date | None  # the first pair's first day
    days: int
    parts: list[Part]  # the whole first
    tools: dict[str, int]  # how often the agent used each
    stop_pct: float | None  # how far under its price the mean buy put its stop
    repair: Repair

    @property
    def enough_days(self) -> bool:
        return self.days >= ENOUGH_DAYS


def _pct(growth: float) -> float:
    return round(100 * (growth - 1), 2)


def line(name: str, values: list[float]) -> Line:
    peak, worst = values[0], 0.0
    for v in values:
        peak = max(peak, v)
        worst = min(worst, v / peak - 1)
    return Line(name, _pct(values[-1] / values[0]), round(100 * worst, 2))


def compare(
    books: Mapping[str, Days], sat: Mapping[str, date], period: Period | None = None
) -> Pairs | None:
    """The gaps over the days every book has, none before all of them had sat down
    (``sat``: the day of each book's first session)."""
    period = period or Period("all")
    pairs = [(a, b) for a, b in AGENT_PAIRS if all(x in books and x in sat for x in (a, b))]
    if len(pairs) < 2:
        return None
    every = [book for pair in pairs for book in pair]
    start = max(sat[book] for book in every)
    common = sorted(
        d
        for d in set.intersection(*(set(books[book]) for book in every))
        if d >= start and period.holds(d)
    )
    if not common:
        return None

    def gained(book: Days) -> float:
        return 100 * (book[common[-1]][1] / book[common[0]][0] - 1)

    gaps = [round(gained(books[a]) - gained(books[b]), 2) for a, b in pairs]
    return Pairs(common[0], common[-1], len(common), gaps)


@dataclass(slots=True)
class _Moves:
    """What went through a book's cash in a day."""

    bought: float = 0.0
    sold: float = 0.0
    other: float = 0.0  # fees and dividends, on the account that has them


def invested(days: Days, moves: Mapping[date, _Moves]) -> dict[date, float]:
    """The dollars in stocks at each close: the equity less the cash its own orders
    left. No price is needed, so a split cannot bend it."""
    if not days:
        return {}
    cash = days[min(days)][0]  # every book opened in cash
    left = sorted(moves)
    out = {}
    for day in sorted(days):
        while left and left[0] <= day:
            m = moves[left.pop(0)]
            cash += m.sold - m.bought + m.other
        out[day] = days[day][1] - cash
    return out


def _measured(
    name: str,
    days: Days,
    window: list[date],
    moves: Mapping[date, _Moves],
    spus: Mapping[date, float],
) -> Book:
    """``name`` over ``window``, a run of its ``days``."""
    stocks = invested(days, moves)
    before = {d: p for p, d in zip([None, *sorted(days)], sorted(days), strict=False)}
    at_work, index, scaled, with_buys = 1.0, 1.0, 1.0, 1.0
    known = True
    for d in window:
        start, end = days[d]
        prev = before[d]
        held = stocks[prev] if prev is not None else 0.0
        # The day's result on what was in stocks at the last close and what was added.
        base = held + moves.get(d, _Moves()).bought
        if base > 0:
            at_work *= 1 + (end - start) / base
        now, then = spus.get(d), _last_before(spus, d)
        if now is None or then is None:
            known = False
            continue
        index *= now / then
        scaled *= 1 + (held / start) * (now / then - 1)
        # Money sold and put back the same day is not held twice.
        with_buys *= 1 + min(1.0, base / start) * (now / then - 1)
    whole = line(name, [days[window[0]][0], *(days[d][1] for d in window)])
    had = any(stocks[d] > 0 or moves.get(d, _Moves()).bought for d in window)
    return Book(
        name,
        window[0],
        len(window),
        whole.return_pct,
        whole.worst_fall_pct,
        round(100 * sum(stocks[d] / days[d][1] for d in window) / len(window), 1),
        _pct(at_work) if had else None,
        _pct(index) if known else None,
        _pct(scaled) if known else None,
        _pct(with_buys) if known else None,
    )


def _last_before(closes: Mapping[date, float], day: date) -> float | None:
    earlier = [d for d in closes if d < day]
    return closes[max(earlier)] if earlier else None


def _index(
    name: str, bars: Mapping[str, Mapping[date, tuple[float, float]]], first: date, last: date
) -> Index | None:
    """``bars``: by adjustment, each day's (open, close)."""
    full = {d: c for d, (_, c) in bars.get("all", {}).items()}
    base = _last_before(full, first)
    days = sorted(d for d in full if first <= d <= last)
    if base is None or not days:
        return None
    whole = line(name, [base, *(full[d] for d in days)])
    raw = {d: c for d, (_, c) in bars.get("raw", {}).items()}
    paid = _last_before(raw, first)
    opened = bars["all"][days[0]][0] if days[0] == first else None
    return Index(
        name,
        whole.return_pct,
        _pct(raw[days[-1]] / paid) if paid and days[-1] in raw else None,
        _pct(full[days[-1]] / opened) if opened else None,
        whole.worst_fall_pct,
    )


class _Record:
    """Everything the score is made of, read once."""

    def __init__(self) -> None:
        self.days: dict[str, Days] = {}
        self.sat: dict[str, date] = {}
        self.moves: dict[str, dict[date, _Moves]] = defaultdict(lambda: defaultdict(_Moves))
        self.bars: dict[str, dict[str, dict[date, tuple[float, float]]]] = {}
        self.core: list[tuple[date, float]] = []
        self.trades: list[Any] = []
        self.sessions: list[Any] = []
        self.tools: dict[str, int] = {}


async def _read(engine: AsyncEngine) -> _Record:
    r = _Record()
    async with engine.connect() as conn:

        async def rows(sql: str, **params: Any) -> list[Any]:
            return list((await conn.execute(text(sql), params)).all())

        books = list(AGENT_BOOKS)
        r.sessions = await rows(
            "SELECT book, day, status, cost_usd, prompt_version FROM agent_sessions "
            "WHERE book = ANY(:b) ORDER BY started_at, id",
            b=books,
        )
        for s in r.sessions:
            if s.status != "failed":  # a session that failed decided nothing
                r.sat.setdefault(s.book, s.day)
        for x in await rows(
            "SELECT account, date::date AS day, starting_equity AS a, ending_equity AS z "
            "FROM daily_pnl WHERE account = ANY(:b) AND ending_equity IS NOT NULL "
            "ORDER BY date",
            b=books,
        ):
            r.days.setdefault(x.account, {})[x.day] = (float(x.a), float(x.z))
        for x in await rows(
            "SELECT book, (submitted_at AT TIME ZONE :tz)::date AS day, side, "
            "sum(filled_quantity * filled_price) AS dollars FROM agent_orders "
            "WHERE book = ANY(:b) AND filled_quantity > 0 GROUP BY 1, 2, 3",
            b=books,
            tz=MARKET_TZ.key,
        ):
            m = r.moves[x.book][x.day]
            if x.side == "buy":
                m.bought += float(x.dollars)
            else:
                m.sold += float(x.dollars)
        for x in await rows(
            "SELECT transaction_time::date AS day, sum(net_amount) AS dollars "
            "FROM broker_activities WHERE account = :a AND activity_type <> 'FILL' "
            "AND net_amount IS NOT NULL GROUP BY 1",
            a=AGENT,
        ):
            r.moves[AGENT][x.day].other += float(x.dollars)
        for x in await rows(
            "SELECT symbol, adjustment, day, open, close FROM daily_bars "
            "WHERE symbol = ANY(:s) AND day >= :d",
            s=list(INDEXES),
            d=min((min(d) for d in r.days.values()), default=date.max - timedelta(days=30))
            - timedelta(days=14),
        ):
            r.bars.setdefault(x.symbol, {}).setdefault(x.adjustment, {})[x.day] = (
                float(x.open),
                float(x.close),
            )
        r.core = [
            (x.day, float(x.equity))
            for x in await rows(
                "SELECT day, equity FROM broker_equity WHERE account = :a AND equity > 0 "
                "ORDER BY day",
                a=CORE_PAPER,
            )
        ]
        r.trades = await rows(
            "SELECT book, (opened_at AT TIME ZONE :tz)::date AS day, entry_price, exit_price, "
            "initial_stop, closed_at FROM agent_positions WHERE book = ANY(:b)",
            b=books,
            tz=MARKET_TZ.key,
        )
        r.tools = {
            x.tool: x.n
            for x in await rows(
                "SELECT t.tool, count(*) AS n FROM agent_steps t "
                "JOIN agent_sessions s ON s.id = t.session_id "
                "WHERE s.book = :b AND t.tool IS NOT NULL "
                "GROUP BY t.tool ORDER BY n DESC",
                b=AGENT,
            )
        }
    return r


def _trades(r: _Record, book: str, period: Period) -> Trades:
    bought = [t for t in r.trades if t.book == book and period.holds(t.day)]
    closed = [t for t in bought if t.closed_at is not None]
    gains = [t.exit_price / t.entry_price - 1 for t in closed if t.exit_price]
    sessions = [s for s in r.sessions if s.book == book and period.holds(s.day)]
    return Trades(
        book,
        len(closed),
        sum(g > 0 for g in gains),
        round(100 * sum(gains) / len(gains), 2) if gains else None,
        len(bought) - len(closed),
        len(sessions),
        sum(s.status == "failed" for s in sessions),
        round(sum(float(s.cost_usd or 0) for s in sessions), 2),
        tuple(dict.fromkeys(s.prompt_version for s in sessions)),
    )


def _part(r: _Record, period: Period, newest: date | None) -> Part | None:
    def window(book: str) -> list[date]:
        """Its days in the period, from its first session to the newest index close."""
        return sorted(
            d
            for d in r.days.get(book, {})
            if book in r.sat
            and d >= r.sat[book]
            and period.holds(d)
            and (newest is None or d <= newest)
        )

    own = window(AGENT)
    if not own:
        return None
    first, last = own[0], own[-1]
    spus = {d: c for d, (_, c) in r.bars.get(HALAL, {}).get("all", {}).items()}
    core = [e for d, e in r.core if d < first][-1:] + [e for d, e in r.core if first <= d <= last]
    return Part(
        period.name,
        first,
        last,
        len(own),
        [
            _measured(book, r.days[book], days, r.moves[book], spus)
            for book in AGENT_BOOKS
            if (days := window(book))
        ],
        line(CORE_PAPER, core) if len(core) > 1 else None,
        [x for s in INDEXES if (x := _index(s, r.bars.get(s, {}), first, last)) is not None],
        [_trades(r, book, period) for book in AGENT_BOOKS],
        compare(
            {b: {d: v for d, v in r.days[b].items() if d <= last} for b in r.days}, r.sat, period
        ),
    )


async def score(engine: AsyncEngine, *, mark: Repair | None = None) -> Score:
    mark = mark or repair()
    r = await _read(engine)
    # An evening's bars come in hours after its close: a day without them is not compared yet.
    newest = max(r.bars.get(HALAL, {}).get("all", {}), default=None)
    parts = [p for period in mark.periods() if (p := _part(r, period, newest)) is not None]
    stops = [1 - t.initial_stop / t.entry_price for t in r.trades if t.initial_stop]
    return Score(
        parts[0].since if parts else None,
        parts[0].days if parts else 0,
        parts,
        r.tools,
        round(100 * sum(stops) / len(stops), 1) if stops else None,
        mark,
    )


# ── the first pair on even terms ─────────────────────────────────────


@dataclass(frozen=True, slots=True)
class Terms:
    """What a book paid for its fills, and what it is owed in dividends."""

    book: str
    buys: int  # orders the whole market traded beside, in their minute or the next
    buy_cost_bp: float | None  # paid above that minute's average price, mean
    sales: int
    sale_cost_bp: float | None  # received under it
    unmeasured: int
    fills_pct: float  # both together, in points of the period's first equity
    dividends_due: float  # on shares held through an ex-date, dollars
    dividends_credited: float
    dividends_pct: float  # still owed, in points of the period's first equity


@dataclass(frozen=True, slots=True)
class Even:
    """Every book's terms, and the gaps once they are taken out."""

    since: date
    terms: dict[str, Terms]
    gaps: list[float]  # as scored
    even_gaps: list[float]  # fills at the minute's average, dividends counted


async def even_terms(engine: AsyncEngine, market: Any, period: Period | None = None) -> Even | None:
    """The gaps with every order at the whole market's average price in the minute it
    was sent, and every dividend counted, over ``compare``'s days.

    ``market``: data/alpaca_market.AlpacaMarketData. Reads Alpaca: one call an order.
    What a cancelled order cost by its delay stays in the figures.
    """
    period = period or Period("all")
    r = await _read(engine)
    newest = max(r.bars.get(HALAL, {}).get("all", {}), default=None)
    days = {
        b: {d: v for d, v in x.items() if newest is None or d <= newest} for b, x in r.days.items()
    }
    pairs = compare(days, r.sat, period)
    if pairs is None:
        return None
    first, last = pairs.since, pairs.through
    async with engine.connect() as conn:
        orders = (
            await conn.execute(
                text(
                    "SELECT book, symbol, side, submitted_at, filled_quantity AS qty, "
                    "filled_price AS price FROM agent_orders WHERE book = ANY(:b) "
                    "AND filled_quantity > 0 AND (submitted_at AT TIME ZONE :tz)::date "
                    "BETWEEN :f AND :l ORDER BY submitted_at"
                ),
                {"b": list(AGENT_BOOKS), "tz": MARKET_TZ.key, "f": first, "l": last},
            )
        ).all()
        held = (
            await conn.execute(
                text(
                    "SELECT book, symbol, quantity, (opened_at AT TIME ZONE :tz)::date AS opened, "
                    "(closed_at AT TIME ZONE :tz)::date AS closed FROM agent_positions "
                    "WHERE book = ANY(:b)"
                ),
                {"b": list(AGENT_BOOKS), "tz": MARKET_TZ.key},
            )
        ).all()
        credited = (
            await conn.execute(
                text(
                    "SELECT coalesce(sum(net_amount), 0) FROM broker_activities "
                    "WHERE account = :a AND activity_type LIKE 'DIV%' "
                    "AND transaction_time::date BETWEEN :f AND :l"
                ),
                {"a": AGENT, "f": first, "l": last},
            )
        ).scalar()
    paid = (
        await market.cash_dividends({h.symbol for h in held}, start=first, end=last) if held else []
    )
    averages: dict[tuple[str, datetime], float | None] = {}
    for o in orders:
        minute = o.submitted_at.replace(second=0, microsecond=0)
        if (o.symbol, minute) not in averages:
            # Its own minute, or the next when nobody traded in it (the end is included).
            bars = await market.minute_bars(
                o.symbol, start=minute, end=minute + timedelta(seconds=119)
            )
            averages[o.symbol, minute] = (
                float(bars[0]["vw"]) if bars and bars[0].get("vw") else None
            )
    terms = {}
    for book in AGENT_BOOKS:
        if book not in days or first not in days[book]:
            continue
        base = days[book][first][0]
        costs: dict[str, list[float]] = {"buy": [], "sell": []}
        dollars, missing = 0.0, 0
        for o in (o for o in orders if o.book == book):
            fair = averages[o.symbol, o.submitted_at.replace(second=0, microsecond=0)]
            if fair is None:
                missing += 1
                continue
            worse = (o.price - fair) if o.side == "buy" else (fair - o.price)
            costs[o.side].append(1e4 * worse / fair)
            dollars += worse * o.qty
        # A sale on the ex-date keeps the dividend; a buy on it does not get it.
        due = sum(
            float(d["rate"]) * h.quantity
            for d in paid
            for h in held
            if h.book == book
            and h.symbol == str(d["symbol"]).upper()
            and h.opened < (ex := date.fromisoformat(d["ex_date"]))
            and (h.closed is None or h.closed >= ex)
        )
        got = float(credited or 0) if book == AGENT else 0.0
        terms[book] = Terms(
            book,
            len(costs["buy"]),
            _mean(costs["buy"]),
            len(costs["sell"]),
            _mean(costs["sell"]),
            missing,
            round(100 * dollars / base, 3),
            round(due, 2),
            round(got, 2),
            round(100 * (due - got) / base, 3),
        )
    played = [(a, b) for a, b in AGENT_PAIRS if a in terms and b in terms]

    def owed(book: str) -> float:
        return terms[book].fills_pct + terms[book].dividends_pct

    even = [
        round(gap + owed(a) - owed(b), 2) for gap, (a, b) in zip(pairs.gaps, played, strict=True)
    ]
    return Even(first, terms, pairs.gaps, even)


def _mean(values: list[float]) -> float | None:
    return round(sum(values) / len(values), 1) if values else None
