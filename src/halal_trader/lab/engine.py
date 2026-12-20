"""A rule on one stored session: what it would have bought, and what that returned.

The same mechanics as the two pre-registered tests of 2026-12-20
(research/open_gainers.py, research/opening_range.py), on the lab's stored
sessions: the last trade before the buy time decides, the buy is the first
trade at or after it, a sale is the last trade before the sell time or the
close, a bar that reaches the stop sells there (the bar of the buy included,
the worse order assumed), and every trade pays a one-way cost both ways by
the dollars its name trades.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import date
from typing import Any, Final

import numpy as np

from halal_trader.lab.rules import GRADES, Rule
from halal_trader.lab.store import BARS, C, Day, H, L, O, V

TECH: Final = frozenset({"Semiconductors", "Software & internet", "Computer hardware"})
MIN_PRICE: Final = 5.0
MIN_DOLLARS: Final = 1_000_000.0
MAX_MOVE: Final = 3.0
# one way, by dollars traded from the open to the buy (rank rules)
RANK_COSTS: Final = ((20_000_000.0, 0.0007), (5_000_000.0, 0.0015), (0.0, 0.0030))
# the breakout's, by mean daily dollars
BREAKOUT_COSTS: Final = ((100_000_000.0, 0.0007), (20_000_000.0, 0.0015), (0.0, 0.0030))
IN_PLAY: Final = 20
STOP_ATR: Final = 0.10
MIN_VOLUME: Final = 1_000_000.0
MIN_ATR: Final = 0.50


@dataclass(frozen=True)
class Pick:
    symbol: str
    entry: float
    exit: float
    stopped: bool
    cost: float
    score: float  # what the rule ranked it by

    @property
    def gross(self) -> float:
        return self.exit / self.entry - 1

    @property
    def net(self) -> float:
        return self.gross - 2 * self.cost

    def view(self) -> dict[str, Any]:
        return {
            "symbol": self.symbol,
            "entry": round(self.entry, 4),
            "exit": round(self.exit, 4),
            "stopped": self.stopped,
            "net": round(self.net, 6),
        }


@dataclass(frozen=True)
class Result:
    day: date
    picks: list[Pick]
    net: float  # the session's return: mean of the picks, or the 20-slot account
    gross: float

    def view(self) -> dict[str, Any]:
        return {
            "net": round(self.net, 6),
            "gross": round(self.gross, 6),
            "picks": [p.view() for p in self.picks],
        }


def bar_of(at: str) -> int:
    """The index of the bar starting at ``at`` ("close" is past the last)."""
    if at == "close":
        return BARS
    hh, mm = (int(x) for x in at.split(":"))
    return ((hh - 9) * 60 + mm - 30) // 5


def _cost(dollars: float, buckets: tuple[tuple[float, float], ...]) -> float:
    return next(c for floor, c in buckets if dollars >= floor)


def last_close(bars: np.ndarray, upto: int) -> tuple[int, float] | None:
    """The last bar before index ``upto`` with a trade, and its close."""
    closes = bars[:upto, C]
    traded = np.flatnonzero(~np.isnan(closes))
    return None if traded.size == 0 else (int(traded[-1]), float(closes[traded[-1]]))


def _first_open(bars: np.ndarray, start: int) -> tuple[int, float] | None:
    opens = bars[start:, O]
    traded = np.flatnonzero(~np.isnan(opens))
    return None if traded.size == 0 else (start + int(traded[0]), float(opens[traded[0]]))


def _out(bars: np.ndarray, filled: int, stop: float | None, upto: int) -> tuple[float, bool]:
    """Where a long filled in bar ``filled`` comes out by bar ``upto`` (exclusive)."""
    if stop is not None and bars[filled, L] <= stop:
        return stop, True
    last = float(bars[filled, C])
    for k in range(filled + 1, upto):
        if np.isnan(bars[k, C]):
            continue
        if stop is not None:
            if bars[k, O] <= stop:
                return float(bars[k, O]), True
            if bars[k, L] <= stop:
                return stop, True
        last = float(bars[k, C])
    return last, False


def _passes(rule: Rule, d: Day, i: int, buy_minute: float) -> bool:
    if "tech" in rule.filters and d.sectors[i] not in TECH:
        return False
    grade = d.grades[i]
    if rule.min_grade != "C" and (
        grade not in GRADES or GRADES.index(grade) > GRADES.index(rule.min_grade)
    ):
        return False
    return not ("news" in rule.filters and not (d.news[i] <= buy_minute))


def rank(rule: Rule, d: Day) -> Result | None:
    """A rank rule's session; None when fewer than ``top`` names qualify."""
    b = bar_of(rule.buy_at)
    s = bar_of(rule.sell_at)
    scored = []
    for i, symbol in enumerate(d.symbols):
        bars, prev = d.bars[i], float(d.prev[i])
        signal = last_close(bars, b)
        entry = _first_open(bars, b)
        if signal is None or entry is None or prev <= 0 or entry[0] >= s:
            continue
        price = signal[1]
        dollars = float(np.nansum(bars[:b, C] * bars[:b, V]))
        move = price / prev - 1
        if move >= MAX_MOVE:
            continue
        if "floor" in rule.filters and (price < MIN_PRICE or dollars < MIN_DOLLARS):
            continue
        if not _passes(rule, d, i, b * 5):
            continue
        open0 = float(bars[0, O])
        if rule.rank_by == "gain":
            score = move
        elif rule.rank_by == "gap":
            if math.isnan(open0):
                continue
            score = open0 / prev - 1
        elif rule.rank_by == "since_open":
            if math.isnan(open0):
                continue
            score = price / open0 - 1
        else:
            usual = float(d.usual[i, signal[0]])
            traded = float(np.nansum(bars[:b, V]))
            if not usual > 0:
                continue
            score = traded / usual
        scored.append((score, symbol, i, entry, dollars))
    scored.sort(key=lambda x: (-x[0], x[1]))
    if len(scored) < rule.top:
        return None
    picks = []
    for score, symbol, i, (filled, price), dollars in scored[: rule.top]:
        bars = d.bars[i]
        stop = price * (1 - rule.stop) if rule.stop else None
        out, stopped = _out(bars, filled, stop, s)
        picks.append(Pick(symbol, price, out, stopped, _cost(dollars, RANK_COSTS), score))
    return Result(
        d.day,
        picks,
        net=sum(p.net for p in picks) / len(picks),
        gross=sum(p.gross for p in picks) / len(picks),
    )


def breakout(rule: Rule, d: Day) -> Result:
    """The long opening-range breakout on the 20 names in play; a 20-slot account."""
    cands = []
    for i, symbol in enumerate(d.symbols):
        bars, prev = d.bars[i], float(d.prev[i])
        atr, vol, first = float(d.atr[i]), float(d.volume[i]), float(d.first[i])
        if math.isnan(bars[0, O]) or not (first > 0) or math.isnan(atr):
            continue
        rvol = float(bars[0, V]) / first
        if prev < MIN_PRICE or vol < MIN_VOLUME or atr < MIN_ATR or rvol < 1.0:
            continue
        if not _passes(rule, d, i, 5):
            continue
        cands.append((rvol, symbol, i))
    cands.sort(key=lambda x: (-x[0], x[1]))
    picks = []
    for rvol, symbol, i in cands[:IN_PLAY]:
        bars = d.bars[i]
        if not bars[0, C] > bars[0, O]:
            continue
        level = float(bars[0, H])
        hit = np.flatnonzero(bars[1:, H] >= level)
        if hit.size == 0:
            continue
        filled = 1 + int(hit[0])
        entry = max(level, float(bars[filled, O]))
        out, stopped = _out(bars, filled, entry - STOP_ATR * float(d.atr[i]), BARS)
        cost = _cost(float(d.volume[i]) * float(d.prev[i]), BREAKOUT_COSTS)
        picks.append(Pick(symbol, entry, out, stopped, cost, rvol))
    return Result(
        d.day,
        picks,
        net=sum(p.net for p in picks) / IN_PLAY,
        gross=sum(p.gross for p in picks) / IN_PLAY,
    )


def evaluate(rule: Rule, d: Day) -> Result | None:
    return breakout(rule, d) if rule.kind == "breakout" else rank(rule, d)
