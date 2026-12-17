"""How the forecasts turned out, and the bold paper book that acts on them.

Both are worked out afresh from the stored forecasts and the stored prices, so
there is no second set of books to disagree with the first: a forecast row is
never changed, and a price is what it was.

**The bold book** holds the ten stocks the living forecasters rank highest, in
equal parts, always fully invested, and looks again every five sessions. It buys
at the open after the forecast. It waits for nothing: that is its point. It is
paper, and stays paper until it has beaten the halal average after costs by more
than luck explains.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date
from typing import Final

import numpy as np

from halal_trader.agent.ideas import COST
from halal_trader.agent.panel import HALAL_INDEX, MARKET, Floats, Panel
from halal_trader.foresight.exam import TOP, outcomes, ranks

REBALANCE: Final = 5
Forecasts = dict[tuple[str, int], dict[date, dict[str, float]]]


@dataclass(frozen=True, slots=True)
class Mark:
    forecaster: str
    hold: int
    nights: int  # whose outcome is known
    waiting: int
    right_pct: float | None  # above 50 and it beat the middle, or below and it did not
    rank_corr: float | None
    brier: float | None  # only for probabilities; always saying 50 gives 0.25


def marks(panel: Panel, forecasts: Forecasts, *, probabilities: frozenset[str]) -> list[Mark]:
    column = {d: t for t, d in enumerate(panel.days)}
    results: dict[int, Floats] = {}
    out = []
    for (who, hold), nights in sorted(forecasts.items()):
        if hold not in results:
            results[hold] = outcomes(panel, hold)
        right, corr, brier = [], [], []
        waiting = 0
        for day, scores in nights.items():
            t = column.get(day)
            if t is None or t + hold >= len(panel.days):
                waiting += 1
                continue
            real = results[hold][:, t]
            middle = float(np.nanmedian(real))
            pairs = [
                (p, float(real[i]))
                for s, p in scores.items()
                if (i := panel.row.get(s)) is not None and np.isfinite(real[i])
            ]
            if len(pairs) < 10:
                continue
            said, got = (np.array(x) for x in zip(*pairs, strict=True))
            won = got > middle
            if said.std() > 0:
                corr.append(float(np.corrcoef(ranks(said), ranks(got))[0, 1]))
            line = 0.5 if who in probabilities else float(np.median(said))
            spoke = said != line
            if spoke.any():
                right.append(float(((said > line) == won)[spoke].mean()))
            if who in probabilities:
                brier.append(float(np.mean((said - won) ** 2)))
        out.append(
            Mark(
                who,
                hold,
                len(corr),
                waiting,
                round(100 * float(np.mean(right)), 1) if right else None,
                round(float(np.mean(corr)), 3) if corr else None,
                round(float(np.mean(brier)), 3) if brier else None,
            )
        )
    return out


def blend(forecasts: Forecasts, day: date) -> dict[str, float]:
    """Each stock's average place among the stocks each forecaster spoke about."""
    places: dict[str, list[float]] = {}
    for nights in forecasts.values():
        scores = nights.get(day)
        if scores:
            for s, place in zip(scores, ranks(np.array(list(scores.values()))), strict=True):
                places.setdefault(s, []).append(float(place))
    return {s: sum(p) / len(p) for s, p in places.items()}


@dataclass
class BoldBook:
    since: date | None = None
    value: float = 1.0
    halal: float = 1.0  # SPUS over the same stretch
    market: float = 1.0
    sessions: int = 0
    holds: list[str] = field(default_factory=list)
    next_buys: list[str] = field(default_factory=list)  # chosen, not bought yet


def bold_book(panel: Panel, forecasts: Forecasts) -> BoldBook:
    """The book's whole life, from its first forecast to the last stored close."""
    book = BoldBook()
    made = sorted({d for nights in forecasts.values() for d in nights})
    column = {d: t for t, d in enumerate(panel.days)}
    nights = {column[d]: d for d in made if d in column}
    if not nights:
        return book
    close, opened = panel.close, panel.open
    weights: dict[int, float] = {}
    chosen: list[int] | None = None
    looked = -REBALANCE
    start: int | None = None
    for t in range(min(nights), len(panel.days)):
        if chosen is not None:
            # Sold and bought at this morning's open; what is kept pays nothing.
            held, overnight = _carried(
                weights, {i: _open(opened, close, i, t) / _last(close, i, t - 1) for i in weights}
            )
            target = {i: 1 / len(chosen) for i in chosen}
            traded = sum(
                abs(target.get(i, 0.0) - held.get(i, 0.0)) for i in target.keys() | held.keys()
            )
            weights, today = _carried(
                target, {i: float(close[i, t] / opened[i, t]) for i in target}
            )
            book.value *= overnight * (1 - COST * traded) * today
            if start is None:
                start, book.since = t, panel.days[t]
            chosen = None
        elif weights:
            weights, today = _carried(
                weights, {i: _last(close, i, t) / _last(close, i, t - 1) for i in weights}
            )
            book.value *= today
        if t in nights and t - looked >= REBALANCE:
            best = sorted(blend(forecasts, nights[t]).items(), key=lambda x: (-x[1], x[0]))
            rows = [panel.row[s] for s, _ in best if s in panel.row]
            rows = [i for i in rows if panel.halal[i, t]]
            # A name that does not open tomorrow cannot be bought tomorrow.
            if t + 1 < len(panel.days):
                rows = [i for i in rows if np.isfinite(opened[i, t + 1] * close[i, t + 1])]
            chosen, looked = rows[:TOP] or None, t
    book.holds = [panel.symbols[i] for i in weights]
    book.next_buys = [panel.symbols[i] for i in chosen or ()]
    if start is not None:
        book.sessions = len(panel.days) - start
        for name, attribute in ((HALAL_INDEX, "halal"), (MARKET, "market")):
            i = panel.row[name]
            setattr(book, attribute, float(close[i, -1] / opened[i, start]))
    return book


def _carried(weights: dict[int, float], moved: dict[int, float]) -> tuple[dict[int, float], float]:
    """(the weights after each name moved, how much the whole grew)."""
    grown = {i: w * moved[i] for i, w in weights.items()}
    total = sum(grown.values()) if grown else 1.0
    return {i: w / total for i, w in grown.items()}, total


def _last(close: Floats, i: int, t: int) -> float:
    """The close at ``t``, or the last one before a gap."""
    while t > 0 and np.isnan(close[i, t]):
        t -= 1
    return float(close[i, t])


def _open(opened: Floats, close: Floats, i: int, t: int) -> float:
    """This morning's open, or the last close where it did not trade."""
    return float(opened[i, t]) if np.isfinite(opened[i, t]) else _last(close, i, t - 1)
