"""The page a session starts from: the market, the book, and what happened since."""

from __future__ import annotations

from typing import Any, Final

import numpy as np
from sqlalchemy import text

from halal_trader.agent import ideas, reins
from halal_trader.agent.desk import Desk
from halal_trader.agent.panel import HALAL_INDEX, MARKET, Panel
from halal_trader.agent.toolbox import table
from halal_trader.market_hours import now_eastern, today_eastern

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


async def write(desk: Desk, panel: Panel, *, why: str) -> str:
    """The part both books are given."""
    state = await desk.state()
    now = now_eastern()
    lines = [
        f"It is {now:%A %Y-%m-%d, %H:%M} in New York. You are here because: {why}.",
        "",
        market(panel),
        "",
        f"The portfolio: ${state.equity:,.2f}, of which ${max(0.0, state.cash):,.2f} in cash; "
        f"{100 * state.day_change:+.2f}% today.",
        "Room left: " + ", ".join(f"{k} {v}" for k, v in reins.room(state, desk.limits).items()),
        "",
        await _holdings(desk, panel),
    ]
    if past := await _past(desk):
        lines += ["", past]
    return "\n".join(lines)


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
            f"The market at the close of {panel.as_of}, %:",
            table(["", "ret_1", "ret_5", "ret_20", "ret_60", "vs_sma_200"], rows),
            f"{int(live.sum())} halal stocks can be bought; {breadth:.0f}% of them are above "
            "their 50-session average.",
            "Average 20-session return by sector: "
            + ", ".join(f"{name} {value:+.1f} ({n})" for value, name, n in ranked),
        ]
    )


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
                "  At the last close: " + ", ".join(f"{k} {latest[k]}" for k in PAGE_COLUMNS)
            )
    return "\n".join(lines)


async def _past(desk: Desk) -> str:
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
    for w in watches:
        level = f" ${w.level:,.2f}" if w.level is not None else ""
        state = "HAPPENED" if w.fired_at else f"open until {w.due}"
        lines.append(f"Watch {w.id}: {w.symbol} {w.kind}{level}, {state}. {w.note}")
    for r in reversed(last):
        lines.append(f"Your summary of {r.started_at:%Y-%m-%d %H:%M}Z: {r.summary}")
    return "\n".join(lines)


def page(panel: Panel, also: set[str]) -> str:
    """The twin's market: the most traded halal names, with the same features."""
    live = ideas.buyable(panel)[:, -1]
    traded = panel.feature("dollar_volume")[:, -1]
    top = sorted((int(i) for i in np.flatnonzero(live)), key=lambda i: -float(traded[i]))
    chosen = [panel.symbols[i] for i in top[:PAGE_NAMES]]
    chosen += sorted(s for s in also if s in panel.row and s not in chosen)
    rows: list[list[Any]] = []
    for s in chosen:
        latest = panel.latest(s)
        close = float(panel.close[panel.row[s], -1])
        rows.append(
            [s, panel.sectors[panel.row[s]], round(close, 2), *(latest[k] for k in PAGE_COLUMNS)]
        )
    return f"The {PAGE_NAMES} most traded halal stocks at the close of {panel.as_of}:\n" + table(
        ["symbol", "sector", "close", *PAGE_COLUMNS], rows
    )
