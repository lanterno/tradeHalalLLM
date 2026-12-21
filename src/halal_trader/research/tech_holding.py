"""Do the best halal tech stocks, held for days or weeks, beat holding them all?
(pre-registered 2026-12-21)

The operator's open-gainers rule lost because two hours of holding cannot pay a
0.2% round trip (open_gainers.py). He then asked for tech only, graded B+ or
better, and said yes to testing the same stocks held for days or weeks. The
question is not whether they rose (tech did) but whether *choosing three* beats
simply holding every one of them.

Pre-registered (written and committed before any result was seen):

* **universe, each session:** names the newest screen dated before the session
  holds halal, in semiconductors, software & internet or computer hardware, with
  that screen's grade A+, A or B+; raw close at least $5; at least $5M traded a
  day on average over 20 sessions; one share class per company (the most traded);
* **prices:** stored daily bars, split- and dividend-adjusted, delisted names
  included. A signal uses closes up to session t; every trade is at the open of
  t+1, which a person reading delayed prices in the evening can do. A name whose
  bars end is sold at its last close;
* **three rules, each buying three names, equal weight:**
  - **G5**, the day's three biggest gainers (close over the previous close, under
    +300%), held 5 sessions; a fifth of the money goes in each day;
  - **G20**, the same held 20 sessions, a twentieth of the money each day;
  - **M**, at each month's end the three that rose most over the last 252
    sessions leaving out the last 21, held to the next month's end;
* **cost, one way**, by the name's 20-session mean dollars a day: 7 bps from
  $100M, 15 bps from $20M, else 30 bps. G5 and G20 pay every purchase and sale;
  M and the benchmark pay on what changes;
* **benchmark, ALL:** every name of the universe, equal weight, at each month's
  end, same costs;
* **windows**, the operator's: 5y (2021-12-20..2026-12-18) and 3y
  (2023-12-20..2026-12-18);
* **verdict per rule**, on the daily return after costs minus ALL's: *supported*
  if the mean is > 0 with t >= 2.4 in both windows, *refuted* if < 0 with
  t <= -2.4 in both, else *inconclusive* (2.4 is 5% shared by three rules). Each
  rule also enters the research ledger, whose deflated Sharpe counts every trial
  ever run; nothing is a candidate for money without passing that too.

Reported, not judged: ten names instead of three; the three biggest losers held
5 sessions (the reversal); SPUS; ALL without the grade; and the years before both
windows, 2017-10-02..2021-12-17.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import date
from typing import Any, Final

import numpy as np
from numpy.typing import NDArray
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncEngine

from halal_trader.research.factor_backtest import Prices, month_ends, split_reused_tickers
from halal_trader.research.open_gainers import MAX_MOVE, TECH

FloatArray = NDArray[np.float64]
BoolArray = NDArray[np.bool_]

GOOD: Final = frozenset({"A+", "A", "B+"})
MIN_PRICE: Final = 5.0
MIN_DOLLARS: Final = 5_000_000.0
LIQUIDITY_DAYS: Final = 20
COST_BUCKETS: Final = ((100_000_000.0, 0.0007), (20_000_000.0, 0.0015), (0.0, 0.0030))
LOOKBACK: Final = 252
SKIP: Final = 21
TOP: Final = 3
T_BAR: Final = 2.4
LAST: Final = date(2026, 12, 18)
JUDGED: Final = ("5y", "3y")
RULES: Final = ("G5", "G20", "M")
WINDOWS: Final = {
    "5y": (date(2021, 12, 20), LAST),
    "3y": (date(2023, 12, 20), LAST),
    "before": (date(2017, 10, 2), date(2021, 12, 17)),
}


@dataclass(frozen=True)
class Market:
    """Day x symbol matrices; ``fill`` is what a trade at that day's open pays."""

    days: list[date]
    symbols: list[str]
    close: FloatArray  # adjusted
    fill: FloatArray  # adjusted open, or the last close when there is no bar
    cost: FloatArray  # one way, known at that day's close
    good: BoolArray  # the universe, known at that day's close
    tech: BoolArray  # the same without the grade


def costs(dollars: FloatArray) -> FloatArray:
    out = np.full(dollars.shape, COST_BUCKETS[-1][1])
    for floor, c in reversed(COST_BUCKETS):
        out[dollars >= floor] = c
    return out


def fills(opens: FloatArray, close: FloatArray) -> FloatArray:
    """The open where there is one, else the last close before it."""
    out = opens.copy()
    last = np.full(close.shape[1], np.nan)
    for t in range(len(out)):
        gone = np.isnan(out[t])
        out[t, gone] = last[gone]
        last = np.where(np.isnan(close[t]), last, close[t])
    return out


def mean_dollars(raw_close: FloatArray, volume: FloatArray) -> FloatArray:
    """Mean raw dollars a day over the last ``LIQUIDITY_DAYS`` sessions (NaN if any is missing)."""
    traded = raw_close * volume
    out = np.full(traded.shape, np.nan)
    for t in range(LIQUIDITY_DAYS - 1, len(traded)):
        out[t] = traded[t - LIQUIDITY_DAYS + 1 : t + 1].mean(axis=0)
    return out


def one_class(allowed: BoolArray, dollars: FloatArray, firm: Sequence[object]) -> BoolArray:
    """Keep each company's most traded share class among ``allowed``."""
    best: dict[object, int] = {}
    for j in map(int, np.flatnonzero(allowed)):
        k = best.get(firm[j])
        if k is None or dollars[j] > dollars[k]:
            best[firm[j]] = j
    out = np.zeros_like(allowed)
    out[list(best.values())] = True
    return out


def day_gain(m: Market, t: int) -> FloatArray:
    move = m.close[t] / m.close[t - 1] - 1 if t else np.full(len(m.symbols), np.nan)
    return np.where(move < MAX_MOVE, move, np.nan)


def momentum(m: Market, t: int) -> FloatArray:
    if t < LOOKBACK:
        return np.full(len(m.symbols), np.nan)
    return np.asarray(m.close[t - SKIP] / m.close[t - LOOKBACK] - 1)


def choose(score: FloatArray, allowed: BoolArray, top: int) -> list[int]:
    """The ``top`` highest scores among ``allowed`` (ties by position, NaN never)."""
    ok = [int(j) for j in np.flatnonzero(allowed & ~np.isnan(score))]
    return sorted(ok, key=lambda j: (-score[j], j))[:top]


def staggered(m: Market, *, hold: int, top: int = TOP, sign: float = 1.0) -> FloatArray:
    """Each interval open t -> open t+1 of a book that puts 1/hold in the day's gainers
    (``sign`` -1: its losers) and sells them ``hold`` sessions later."""
    out = np.zeros(len(m.days))
    for t in range(1, len(m.days) - 1):
        picks = choose(sign * day_gain(m, t), m.good[t], top)
        if len(picks) < top:
            continue
        enter = t + 1
        leave = min(enter + hold, len(m.days) - 1)
        value = (m.fill[enter : leave + 1, picks] / m.fill[enter, picks]).mean(axis=1)
        cost = float(m.cost[t, picks].mean())
        for j in range(len(value) - 1):
            r = value[j + 1] / value[j] - 1 - (cost if j == 0 else 0.0)
            if j == hold - 1:
                r -= cost
            out[enter + j] += r / hold
    return out


def monthly(m: Market, pick: Callable[[int], list[int]]) -> FloatArray:
    """The same intervals of a book put in ``pick(t)``'s names at the open after each
    month's end, equal weight, drifting between; it pays on what changes."""
    ends = {t + 1 for t in month_ends(m.days) if t + 1 < len(m.days)}
    out = np.zeros(len(m.days))
    held = np.zeros(len(m.symbols))
    for t in range(1, len(m.days) - 1):
        cost = 0.0
        if t in ends:
            target = np.zeros(len(m.symbols))
            names = pick(t - 1)
            if names:
                target[names] = 1 / len(names)
            change = np.abs(target - held)
            cost = float(change @ np.nan_to_num(m.cost[t - 1]))
            held = target
        on = held > 0
        if not on.any():
            continue
        move = np.zeros(len(held))
        move[on] = m.fill[t + 1, on] / m.fill[t, on] - 1
        r = float(held @ move)
        out[t] = r - cost
        held = held * (1 + move) / (1 + r)
    return out


def books(m: Market) -> dict[str, FloatArray]:
    """Every rule, the benchmark and what is only reported, as interval returns."""

    def every(where: BoolArray) -> Callable[[int], list[int]]:
        return lambda t: [int(j) for j in np.flatnonzero(where[t])]

    def strongest(top: int) -> Callable[[int], list[int]]:
        return lambda t: choose(momentum(m, t), m.good[t], top)

    return {
        "G5": staggered(m, hold=5),
        "G20": staggered(m, hold=20),
        "M": monthly(m, strongest(TOP)),
        "ALL": monthly(m, every(m.good)),
        "ALL any grade": monthly(m, every(m.tech)),
        "G5 top 10": staggered(m, hold=5, top=10),
        "G20 top 10": staggered(m, hold=20, top=10),
        "M top 10": monthly(m, strongest(10)),
        "losers, 5 sessions": staggered(m, hold=5, sign=-1.0),
    }


@dataclass(frozen=True)
class Line:
    sessions: int
    grown: float  # what $1 became
    a_year: float
    drawdown: float
    active: float  # mean daily return minus ALL's, times 252
    t: float


def line(returns: FloatArray, benchmark: FloatArray) -> Line:
    growth = np.cumprod(1 + returns)
    diff = returns - benchmark
    n = len(returns)
    sd = float(diff.std(ddof=1))
    peak = np.maximum(np.maximum.accumulate(growth), 1.0)
    return Line(
        sessions=n,
        grown=float(growth[-1]),
        a_year=float(growth[-1]) ** (252 / n) - 1,
        drawdown=float((growth / peak - 1).min()),
        active=float(diff.mean()) * 252,
        t=float(diff.mean()) / (sd / math.sqrt(n)) if sd > 0 else 0.0,
    )


def inside(days: Sequence[date], span: tuple[date, date]) -> list[int]:
    """The intervals that open and close within ``span``."""
    return [t for t in range(len(days) - 1) if days[t] >= span[0] and days[t + 1] <= span[1]]


def verdict(by_window: Mapping[str, Line]) -> str:
    ts = [by_window[w].t for w in JUDGED]
    if all(t >= T_BAR for t in ts):
        return "supported"
    return "refuted" if all(t <= -T_BAR for t in ts) else "inconclusive"


async def load(engine: AsyncEngine) -> tuple[Market, FloatArray]:
    """The stored market of every name that ever qualified, and SPUS over the same intervals."""
    from halal_trader.compliance.sectors import sector_of
    from halal_trader.halal.strict import all_screens

    screens = {
        d: {
            r.symbol: (r.grade in GOOD, r.cik)
            for r in rows
            if r.verdict == "halal" and sector_of(r.sic_description) in TECH
        }
        for d, rows in (await all_screens(engine)).items()
    }
    symbols = sorted({s for names in screens.values() for s in names})
    async with engine.connect() as conn:
        rows = (
            await conn.execute(
                text(
                    "SELECT symbol, day, adjustment, open, close, volume FROM daily_bars "
                    "WHERE symbol = ANY(:s) AND day <= :last"
                ),
                {"s": [*symbols, "SPUS", "SPY"], "last": LAST},
            )
        ).all()
    days = sorted({r.day for r in rows if r.symbol == "SPY"})
    di = {d: i for i, d in enumerate(days)}
    si = {s: i for i, s in enumerate(symbols)}
    shape = (len(days), len(symbols))
    opens, close, raw, volume = (np.full(shape, np.nan) for _ in range(4))
    spus = np.full((len(days), 1), np.nan)
    for r in rows:
        if r.day not in di:
            continue
        if r.symbol == "SPUS" and r.adjustment == "all":
            spus[di[r.day], 0] = r.open
        elif r.symbol in si and r.adjustment == "all":
            opens[di[r.day], si[r.symbol]] = r.open
            close[di[r.day], si[r.symbol]] = r.close
        elif r.symbol in si:
            raw[di[r.day], si[r.symbol]] = r.close
            volume[di[r.day], si[r.symbol]] = r.volume
    kept, _ = split_reused_tickers(Prices(days, symbols, close))
    opens[np.isnan(kept.close)] = np.nan

    dollars = mean_dollars(raw, volume)
    sound = (raw >= MIN_PRICE) & (dollars >= MIN_DOLLARS) & ~np.isnan(kept.close)
    good, tech = np.zeros(shape, dtype=bool), np.zeros(shape, dtype=bool)
    order = sorted(screens)
    for t, d in enumerate(days):
        known = [s for s in order if s < d]
        if not known:
            continue
        names = screens[known[-1]]
        firm = [names[s][1] or s if s in names else s for s in symbols]
        halal = np.array([s in names for s in symbols]) & sound[t]
        graded = halal & np.array([s in names and names[s][0] for s in symbols])
        tech[t] = one_class(halal, dollars[t], firm)
        good[t] = one_class(graded, dollars[t], firm)
    market = Market(days, symbols, kept.close, fills(opens, kept.close), costs(dollars), good, tech)
    index = np.zeros(len(days))
    index[:-1] = np.nan_to_num(spus[1:, 0] / spus[:-1, 0] - 1)
    return market, index


def table(m: Market, spus: FloatArray) -> dict[str, dict[str, Line]]:
    """{book: {window: its line against ALL}}."""
    every = {**books(m), "SPUS": spus}
    out: dict[str, dict[str, Line]] = {}
    for label, span in WINDOWS.items():
        at = inside(m.days, span)
        for name, returns in every.items():
            if name == "SPUS" and label == "before":
                continue  # the fund began in December 2019
            out.setdefault(name, {})[label] = line(returns[at], every["ALL"][at])
    return out


async def record(engine: AsyncEngine, m: Market, tables: Mapping[str, dict[str, Line]]) -> Any:
    """Each judged rule in the research ledger, on 5y; {rule: its assessment}."""
    from halal_trader.research.ledger import record_backtest

    every = books(m)
    at = inside(m.days, WINDOWS["5y"])
    return {
        rule: await record_backtest(
            engine,
            strategy="holding.halal_tech",
            config={
                "rule": rule,
                "top": TOP,
                "grades": sorted(GOOD),
                "sectors": sorted(TECH),
                "min_price": MIN_PRICE,
                "min_dollars": MIN_DOLLARS,
                "costs": [list(b) for b in COST_BUCKETS],
            },
            days=[m.days[t] for t in at],
            returns=every[rule][at],
            benchmark=every["ALL"][at],
            benchmark_label="every halal tech name graded B+ or better, equal weight",
            extra={
                "pre_registered_verdict": verdict(tables[rule]),
                "windows": {w: vars(x) for w, x in tables[rule].items()},
            },
        )
        for rule in RULES
    }
