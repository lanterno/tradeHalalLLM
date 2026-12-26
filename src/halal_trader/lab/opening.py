"""The Opening page: today's halal stocks as the morning goes, and what each rule picks.

Read at each request (kept a minute by the route): today's 5-minute bars so far,
16 minutes late on the free data plan, over the history of the stored sessions.
Outside a session it shows the last stored one, whole. Each listed name says
how much of its move came overnight (the gap) and since the open, its volume
against usual by this time of day, the range of its first five minutes and
whether it broke it, and its first news since the close. Display only: no rule
here places an order.
"""

from __future__ import annotations

import asyncio
import dataclasses
import math
from datetime import UTC, date, datetime, time, timedelta
from pathlib import Path
from typing import Any, Final

import numpy as np
from sqlalchemy.ext.asyncio import AsyncEngine

from halal_trader.compliance.sectors import shown_sector
from halal_trader.lab import engine as lab_engine
from halal_trader.lab import rules, store, writer
from halal_trader.market_hours import MARKET_TZ, is_trading_day

LISTED: Final = 12
FROM_DELAY: Final = timedelta(minutes=16)


def _r(v: float | None, n: int = 4) -> float | None:
    return None if v is None or math.isnan(v) else round(float(v), n)


def name_view(d: store.Day, i: int, upto: int) -> dict[str, Any] | None:
    """One name at bar ``upto`` (exclusive): its morning's facts."""
    bars, prev = d.bars[i], float(d.prev[i])
    last = lab_engine.last_close(bars, upto)
    if last is None or math.isnan(bars[0, store.O]) or prev <= 0:
        return None
    k, price = last
    open0 = float(bars[0, store.O])
    traded = float(np.nansum(bars[:upto, store.V]))
    usual = float(d.usual[i, k])
    first = float(d.first[i])
    return {
        "symbol": d.symbols[i],
        "sector": shown_sector(d.symbols[i], d.sectors[i]),
        "grade": d.grades[i] or None,
        "previous_close": _r(prev),
        "open": _r(open0),
        "price": _r(price),
        "change": _r(price / prev - 1, 5),
        "gap": _r(open0 / prev - 1, 5),
        "since_open": _r(price / open0 - 1, 5),
        "dollars": round(float(np.nansum(bars[:upto, store.C] * bars[:upto, store.V]))),
        "vs_usual": _r(traded / usual, 2) if usual > 0 else None,
        "first_vs_usual": _r(float(bars[0, store.V]) / first, 2) if first > 0 else None,
        "range_high": _r(float(bars[0, store.H])),
        "range_low": _r(float(bars[0, store.L])),
        "broke": bool(np.nanmax(bars[1:upto, store.H]) >= bars[0, store.H]) if k > 0 else False,
        "news_at": _r(float(d.news[i]), 1) if not math.isnan(d.news[i]) else None,
        "closes": [_r(float(c), 4) for c in bars[: k + 1, store.C]],
    }


def lists(d: store.Day, upto: int) -> dict[str, list[dict[str, Any]]]:
    rows = [v for i in range(len(d.symbols)) if (v := name_view(d, i, upto)) is not None]
    floor = [
        r
        for r in rows
        if (r["price"] or 0) >= lab_engine.MIN_PRICE and r["dollars"] >= lab_engine.MIN_DOLLARS
    ]
    by_change = sorted(floor, key=lambda r: (-(r["change"] or 0), r["symbol"]))
    in_play = sorted(
        (r for r in floor if r["first_vs_usual"] is not None),
        key=lambda r: (-(r["first_vs_usual"] or 0), r["symbol"]),
    )
    return {
        "gainers": [r for r in by_change if (r["change"] or 0) > 0][:LISTED],
        "losers": [r for r in reversed(by_change) if (r["change"] or 0) < 0][:LISTED],
        "in_play": in_play[:LISTED],
    }


def picks_today(data_dir: Path, d: store.Day, upto: int) -> list[dict[str, Any]]:
    """Each rule's picks on this session so far; a rule whose buy time has not come waits."""
    out: list[dict[str, Any]] = []
    partial = _cut(d, upto)
    for rule in rules.all_rules(data_dir):
        buy = 1 if rule.kind == "breakout" else lab_engine.bar_of(rule.buy_at)
        if upto <= buy:
            out.append({"id": rule.id, "title": rule.title, "waits_for": rule.buy_at, "picks": []})
            continue
        r = lab_engine.evaluate(rule, partial)
        out.append(
            {
                "id": rule.id,
                "title": rule.title,
                "waits_for": None,
                "picks": [p.view() for p in r.picks] if r is not None else [],
            }
        )
    return out


def _cut(d: store.Day, upto: int) -> store.Day:
    """The session as known at bar ``upto``: the later bars blank."""
    bars = d.bars.copy()
    bars[:, upto:, :] = np.nan
    return dataclasses.replace(d, bars=bars)


async def build(
    engine: AsyncEngine, settings: Any, data_dir: Path, *, now: datetime
) -> dict[str, Any]:
    """Today so far during a session, else the last stored session."""
    from halal_trader.data.alpaca_market import AlpacaMarketData

    local = now.astimezone(MARKET_TZ)
    today = local.date()
    seen = local - FROM_DELAY
    live = (
        is_trading_day(today)
        and seen.time() >= time(9, 35)
        and not (store.folder(data_dir) / f"{today.isoformat()}.npz").exists()
    )
    if live:
        screens = await writer._universe(engine)
        market = AlpacaMarketData.from_settings(settings)
        try:
            d = await writer.read_session(
                engine,
                market,
                today,
                writer._names_on(screens, today),
                writer.history_before(data_dir, today),
                until=seen,
            )
        finally:
            await market.aclose()
        upto = min(writer.bars_open(today), (seen.hour * 60 + seen.minute - 570) // 5)
    else:
        paths = store.days(data_dir)
        if not paths:
            return {"unavailable": "the lab has no sessions stored yet"}
        d = store.load(paths[-1])
        upto = writer.bars_open(d.day)
    as_of = datetime.combine(d.day, time(9, 30), MARKET_TZ) + timedelta(minutes=5 * upto)
    return {
        "session": d.day.isoformat(),
        "live": live,
        "as_of": as_of.astimezone(UTC).isoformat(),
        "delay_minutes": 16,
        "names": len(d.symbols),
        **lists(d, upto),
        "rules": await asyncio.to_thread(picks_today, data_dir, d, upto),
    }


def last_session(data_dir: Path) -> date | None:
    paths = store.days(data_dir)
    return date.fromisoformat(paths[-1].name[:10]) if paths else None
