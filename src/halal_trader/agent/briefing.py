"""The page a session starts from: the market, the book, and what happened since."""

from __future__ import annotations

import logging
from datetime import datetime, time, timedelta
from typing import Any, Final

import numpy as np
from sqlalchemy import text

from halal_trader.agent import ideas, reins
from halal_trader.agent.desk import Desk
from halal_trader.agent.panel import FEATURES, HALAL_INDEX, MARKET, Panel
from halal_trader.agent.toolbox import table
from halal_trader.events.daily import read_times
from halal_trader.events.stories import filing_session
from halal_trader.market_hours import (
    MARKET_CLOSE,
    MARKET_TZ,
    effective_close_time,
    now_eastern,
    today_eastern,
)
from halal_trader.trading.bars import parse_snapshot

logger = logging.getLogger(__name__)

PAGE_COLUMNS: Final = (
    "ret_1",
    "ret_5",
    "ret_20",
    "rel_60",
    "from_high_250",
    "vs_sma_50",
    "vs_sma_200",
    "rsi_14",
    "atr_pct",
    "volume_ratio",
    "days_since_results",
    "results_move",
)
PAGE_NAMES: Final = 40  # the twin's whole market: the most traded halal names
FRESH_SHOWN: Final = 40
UNKNOWN_SHOWN: Final = 12
ONE_READING: Final = timedelta(hours=1)  # the companies of one reading are this close together
LATE_STORED: Final = timedelta(days=7)  # how far back a filing the figures missed is looked for
SAME_QUARTER: Final = 30  # sessions: results days this near a filing are of the same report
USUAL_STOP: Final = 0.07  # how far under the price the books have put their stops


async def write(desk: Desk, panel: Panel, *, why: str) -> str:
    """The part both books are given."""
    state = await desk.state()
    now = now_eastern()
    invested = sum(h.value for h in state.held)
    lines = [
        f"It is {now:%A %Y-%m-%d, %H:%M} in New York. You are here because: {why}.",
        "",
        market(panel),
        await _fresh_results(desk, panel),
        "",
        f"The portfolio: ${state.equity:,.2f}, of which ${max(0.0, state.cash):,.2f} in cash and "
        f"{100 * invested / state.equity if state.equity > 0 else 0:.0f}% invested; "
        f"{100 * state.day_change:+.2f}% today.",
        _room(desk, state),
        "",
        await _holdings(desk, panel),
    ]
    if past := await _past(desk, panel):
        lines += ["", past]
    return "\n".join(lines)


def _room(desk: Desk, state: reins.BookState) -> str:
    """What each limit leaves, and what the one on total risk does to the invested share."""
    limits, left = desk.limits, reins.room(state, desk.limits)
    return (
        f"Room left: {left['positions_left']} more positions (at most {limits.max_positions}), "
        f"{left['buys_left_today']} buys today, ${left['cash_to_spend']:,.2f} to spend, and "
        f"{left['risk_left_pct']:.2f}% of equity at risk (at most {limits.max_heat_pct:.0%}).\n"
        "At risk is what you would lose from today's prices if every stop were hit, so a holding "
        "that rises takes more of it until its stop is raised. It also caps what can be invested: "
        f"with stops {USUAL_STOP:.0%} under the price, about "
        f"{100 * min(1.0, limits.max_heat_pct / USUAL_STOP):.0f}% of equity."
    )


def _when(at: datetime) -> str:
    return f"{at.astimezone(MARKET_TZ):%a %d %b %H:%M}"


def _closed(panel: Panel) -> datetime:
    return datetime.combine(panel.as_of, effective_close_time(panel.as_of), MARKET_TZ)


async def _fresh_results(desk: Desk, panel: Panel) -> str:
    """Who has filed results that the panel's figures do not hold: they would show a company
    that reported this morning as two months from its last results. And for whom that is not
    known, because EDGAR has not been read since the close, or did not answer."""
    can_buy = ideas.buyable(panel)[:, -1]
    own = {p.symbol for p in await desk.positions()} | await _watched(desk)
    names = {panel.symbols[int(i)] for i in np.flatnonzero(can_buy)} | own
    # One name a company, the book's own before another class of it.
    companies: dict[int, str] = {}
    unknown = []
    for s in sorted(names, key=lambda s: (s not in own, s)):
        cik = panel.company[panel.row[s]] if panel.company and s in panel.row else None
        if cik is None:
            unknown.append(s)
        else:
            companies.setdefault(cik, s)
    at = await read_times(desk.engine)
    closed = _closed(panel)
    current = [at[c] for c in companies if c in at and at[c] > closed]
    unknown += [s for c, s in companies.items() if c not in at or at[c] <= closed]
    unknown.sort(key=lambda s: s not in own)

    async with desk.engine.connect() as conn:
        rows = await conn.execute(
            text(
                "SELECT symbol, published_at FROM events WHERE kind = '8-k' "
                "AND payload->'items' ? '2.02' AND published_at > :t ORDER BY published_at"
            ),
            {"t": datetime.combine(panel.as_of, time(), MARKET_TZ) - LATE_STORED},
        )
        fresh: dict[str, datetime] = {}
        late: dict[str, datetime] = {}  # filed before that close, stored after the figures
        for r in rows:
            symbol = r.symbol
            if symbol not in names and symbol in panel.row and panel.company:
                symbol = companies.get(panel.company[panel.row[symbol]] or -1, symbol)
            if symbol not in names:
                continue
            if filing_session(r.published_at) <= panel.as_of:
                # In the figures, unless it was stored after they were made.
                age = panel.latest(symbol)["days_since_results"] if symbol in panel.row else None
                if age is not None and age <= SAME_QUARTER:
                    continue
                late.setdefault(symbol, r.published_at)
            else:
                fresh.setdefault(symbol, r.published_at)
    said = [f"{s} ({_when(t)})" for s, t in list(fresh.items())[:FRESH_SHOWN]]
    if len(fresh) > FRESH_SHOWN:
        said.append(f"and {len(fresh) - FRESH_SHOWN} more")
    missed = ""
    if late:
        named = ", ".join(f"{s} ({_when(t)})" for s, t in list(late.items())[:FRESH_SHOWN])
        missed = f" Filed before that close, but read too late for the figures here: {named}."
    if not current:
        before = [at[c] for c in companies if c in at]
        last = f"{_when(max(before))} New York" if before else "at no known time"
        found = f" Filed, and in no figure here yet: {', '.join(said)}." if said else ""
        found += missed
        return (
            f"Who has filed results with the SEC since the close of {panel.as_of} is not known: "
            f"the filings were last read {last}.{found}"
        )
    first, last_read = min(current), max(current)
    when = _when(last_read)
    if last_read - first > ONE_READING:
        when = f"{_when(first)} to {when}, by company"
    lines = (
        f"Results filed with the SEC since the close of {panel.as_of}, which no figure here shows "
        f"yet (read {when} New York): {', '.join(said) or 'none'}.{missed}"
    )
    if unknown:
        more = ", ..." if len(unknown) > UNKNOWN_SHOWN else ""
        lines += (
            f" Not known for {len(unknown)} of {len(unknown) + len(current)} companies, whose "
            f"filings could not be read since then: {', '.join(unknown[:UNKNOWN_SHOWN])}{more}."
        )
    return lines


def _results_days(panel: Panel) -> str:
    """How old the results days in the figures are."""
    if panel.filings_read is None:
        return "Results days are from SEC filings read at no known time."
    said = f"Results days are from SEC filings read {_when(panel.filings_read)} New York."
    live = np.flatnonzero(ideas.buyable(panel)[:, -1])
    ciks = {panel.company[int(i)] for i in live} if panel.company else set()
    closed = _closed(panel)
    behind = sum(c is None or c not in panel.read_at or panel.read_at[c] <= closed for c in ciks)
    if behind:
        said += (
            f" For {behind} of {len(ciks)} companies they were last read before that close, and a "
            "results day may be missing."
        )
    return said


def market(panel: Panel) -> str:
    rows = []
    for symbol in (MARKET, HALAL_INDEX):
        latest = panel.latest(symbol)
        rows.append(
            [symbol, *(latest[k] for k in ("ret_1", "ret_5", "ret_20", "ret_60", "vs_sma_200"))]
        )
    live = ideas.buyable(panel)[:, -1]
    above = panel.feature("vs_sma_50")[live, -1]
    breadth = 100 * float(np.mean(above[np.isfinite(above)] > 0)) if live.any() else 0.0
    sectors: dict[str, list[float]] = {}
    month = panel.feature("ret_20")[:, -1]
    for i in np.flatnonzero(live):
        if np.isfinite(month[i]):
            sectors.setdefault(panel.sectors[int(i)], []).append(float(month[i]))
    ranked = sorted(((np.mean(v), k, len(v)) for k, v in sectors.items() if len(v) >= 5))[::-1]
    return "\n".join(
        [
            f"The market at the close of {panel.as_of}{short_session(panel)}, %:",
            table(["", "ret_1", "ret_5", "ret_20", "ret_60", "vs_sma_200"], rows),
            f"{int(live.sum())} halal stocks can be bought; {breadth:.0f}% of them are above "
            "their 50-session average.",
            "Average 20-session return by sector: "
            + ", ".join(f"{name} {value:+.1f} ({n})" for value, name, n in ranked),
            _results_days(panel),
        ]
    )


def short_session(panel: Panel) -> str:
    close = effective_close_time(panel.as_of)
    if close >= MARKET_CLOSE:
        return ""
    return f" (a short session, closed at {close:%H:%M}: every volume_ratio of that day reads low)"


async def _holdings(desk: Desk, panel: Panel) -> str:
    positions = await desk.positions()
    if not positions:
        return "You hold nothing."
    today = today_eastern()
    prices = {p.symbol: p.current_price for p in await desk.broker.get_all_positions()}
    lines = ["You hold:"]
    for p in positions:
        price = prices.get(p.symbol, p.entry_price)
        due = " DUE FOR REVIEW." if p.review_on <= today else f" Review by {p.review_on}."
        target = f", target ${p.target_price:,.2f}" if p.target_price else ""
        lines.append(
            f"- {p.symbol} ({p.sector}): bought {p.opened_at:%Y-%m-%d} at ${p.entry_price:,.2f}, "
            f"now ${price:,.2f} ({100 * (price / p.entry_price - 1):+.1f}%), high since "
            f"${max(p.high_water, price):,.2f}, stop ${p.stop_loss:,.2f}{target}, worth "
            f"${p.quantity * price:,.2f}.{due}\n"
            f"  Why: {p.thesis}\n  Wrong if: {p.invalidation}"
        )
        if p.symbol in panel.row:
            latest = panel.latest(p.symbol)
            lines.append(
                "  At the last close: "
                + ", ".join(
                    f"{k} {'not known' if latest[k] is None else latest[k]}" for k in PAGE_COLUMNS
                )
            )
    return "\n".join(lines)


async def _watched(desk: Desk) -> set[str]:
    async with desk.engine.connect() as conn:
        return {
            r.symbol
            for r in await conn.execute(
                text(
                    "SELECT DISTINCT symbol FROM agent_watches WHERE book = :b AND ended_at IS NULL"
                ),
                {"b": desk.book},
            )
        }


async def on_its_mind(desk: Desk) -> set[str]:
    """What the book holds, watches, or was woken for since it last sat down: the names it is
    sure to be asked about, whatever else its page holds."""
    async with desk.engine.connect() as conn:
        fired = {
            r.symbol
            for r in await conn.execute(
                text(
                    "SELECT DISTINCT symbol FROM agent_watches WHERE book = :b "
                    "AND fired_at > coalesce((SELECT max(started_at) FROM agent_sessions "
                    "WHERE book = :b AND summary IS NOT NULL), '-infinity')"
                ),
                {"b": desk.book},
            )
        }
    return fired | await _watched(desk) | {p.symbol for p in await desk.positions()}


async def _past(desk: Desk, panel: Panel) -> str:
    """Since the last sitting: exits made by code, watches, and its own last words."""
    async with desk.engine.connect() as conn:
        last = (
            await conn.execute(
                text(
                    "SELECT started_at, summary FROM agent_sessions WHERE book = :b "
                    "AND summary IS NOT NULL ORDER BY started_at DESC LIMIT 2"
                ),
                {"b": desk.book},
            )
        ).all()
        since = last[0].started_at if last else None
        sold = (
            await conn.execute(
                text(
                    "SELECT symbol, entry_price, exit_price, exit_reason FROM agent_positions "
                    "WHERE book = :b AND closed_session IS NULL AND closed_at IS NOT NULL "
                    "AND (CAST(:t AS TIMESTAMPTZ) IS NULL OR closed_at > :t) ORDER BY closed_at"
                ),
                {"b": desk.book, "t": since},
            )
        ).all()
        watches = (
            await conn.execute(
                text(
                    "SELECT id, symbol, kind, level, due, note, fired_at FROM agent_watches "
                    "WHERE book = :b AND (ended_at IS NULL OR (fired_at IS NOT NULL "
                    "AND (CAST(:t AS TIMESTAMPTZ) IS NULL OR fired_at > :t))) ORDER BY id"
                ),
                {"b": desk.book, "t": since},
            )
        ).all()
    lines = [
        f"Sold by code since you last sat down: {r.symbol}, "
        f"{100 * (r.exit_price / r.entry_price - 1):+.1f}% ({r.exit_reason})"
        for r in sold
    ]
    prices = await _prices(desk, sorted({w.symbol for w in watches}))
    told: set[tuple[Any, ...]] = set()
    for w in watches:
        # Books of December 2026 hold copies of the desk's own watches on their targets.
        if w.fired_at is None and w.kind != "on_date":
            if (what := (w.symbol, w.kind, w.level)) in told:
                continue
            told.add(what)
        level = f" ${w.level:,.2f}" if w.level is not None else ""
        state = f"HAPPENED {_when(w.fired_at)}" if w.fired_at else f"open until {w.due}"
        now = ""
        if price := prices.get(w.symbol):
            moved = panel.moved(w.symbol, price)
            now = f", now ${price:,.2f}" + (
                f" ({moved:+.1f}% since the close of {panel.as_of})" if moved is not None else ""
            )
        lines.append(f"Watch {w.id}: {w.symbol} {w.kind}{level}, {state}{now}. {w.note}")
    for r in reversed(last):
        lines.append(f"Your summary of {r.started_at:%Y-%m-%d %H:%M}Z: {r.summary}")
    return "\n".join(lines)


async def _prices(desk: Desk, symbols: list[str]) -> dict[str, float]:
    if not symbols:
        return {}
    try:
        payload = await desk.broker.get_stock_snapshot(",".join(symbols)) or {}
    except Exception as exc:  # noqa: BLE001 -- the page is written without them
        logger.warning("%s: no live prices for its watches: %r", desk.book, exc)
        return {}
    out = {}
    for s in symbols:
        # Asked by name: parse_snapshot would read another symbol's entry for a missing one.
        snap = parse_snapshot(payload, s) if s in (payload.get("data") or payload) else None
        if snap and (price := snap.last_trade or snap.daily_close):
            out[s] = float(price)
    return out


def page(panel: Panel, also: set[str]) -> str:
    """The twin's market: the most traded halal names, one row a company, and ``also``."""
    live = ideas.one_a_company(panel)[:, -1]
    traded = panel.feature("dollar_volume")[:, -1]
    top = sorted((int(i) for i in np.flatnonzero(live)), key=lambda i: -float(traded[i]))
    chosen = [panel.symbols[i] for i in top[:PAGE_NAMES]]
    chosen += sorted(s for s in also if s in panel.row and s not in chosen)
    rows: list[list[Any]] = []
    for s in chosen:
        latest = panel.latest(s)
        close = panel.last_price(s)
        rows.append(
            [
                s,
                panel.sectors[panel.row[s]],
                round(close, 2) if close is not None else None,
                *(latest[k] for k in PAGE_COLUMNS),
            ]
        )
    return (
        f"The {PAGE_NAMES} most traded halal stocks, and any other you hold or watch, at the "
        f"close of {panel.as_of}. Nothing in this table is from today: a stock may have moved "
        "since, and you are shown today's price only for what you hold or watch.\n"
        + table(["symbol", "sector", "close", *PAGE_COLUMNS], rows)
        + "\nThe columns (- is not known): "
        + "; ".join(f"{k}: {FEATURES[k]}" for k in PAGE_COLUMNS)
        + "."
    )
