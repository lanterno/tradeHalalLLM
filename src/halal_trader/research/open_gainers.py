"""Does buying the day's top halal gainers at 09:50 and selling at noon make money?
(pre-registered 2026-12-20)

The operator's idea, in his words: "come just 20 minutes after the market opens
and see what are the top stocks and then buy 1, 2, 3 stocks of these top stocks
and stick with it until midday and then sell." The house has tested two near
cousins and both failed net of costs: chasing a 0.5% move in the 20 largest
halal names (intraday_entry.py, quant_trials "research.intraday.chase") and
entering a minute after good news ("fast in"). This rule differs from both: it
ranks every halal name, keeps only the extreme few, and holds two hours. So it
is tested on its own, mechanically, where nobody has looked.

Pre-registered (written before any bar was fetched or any result seen):

* **universe:** each session, every name that the newest point-in-time screen
  dated before the session holds halal (``all_screens``; quarterly before
  October 2026), as the phone's board ranks them;
* **bars:** Alpaca SIP 5-minute bars of the regular session and the previous
  session's daily close, both adjusted for splits (so a split is not a move);
* **signal at 09:50 ET:** a name's move is its last trade before 09:50 (the
  close of the last bar ending by 09:50) over the previous session's close.
  It is **eligible** when that price is at least $5 and at least $1M traded
  from 09:30 to 09:50, and the move is under +300% (a larger one is a reused
  ticker or a bad print);
* **trade:** buy the ``top`` eligible names by move at 09:50 (the open of the
  first bar starting at or after 09:50), sell at noon (the close of the last
  bar ending by 12:00), equal weight. One-way cost by the dollars the name
  traded from 09:30 to 09:50: 7 bps from $20M, 15 bps from $5M, else 30 bps;
* **outcome:** each session's mean net return of its picks is one draw; the
  mean and t are taken across sessions. Also its excess over the gross return
  of every eligible name over the same span (the average halal stock);
* **rule, TOP3 net return**, judged in each window on its own: *supported*
  if the mean net return is > 0 with t >= 2; *refuted* if < 0 with t <= -2;
  otherwise inconclusive. Early closes (13:00) are skipped: the later exits
  do not exist on them.

**Amended 2026-12-20, before any result was seen** (the first run was stopped
at June 2017, having printed only how many names each month read): the
operator asked for the recent market only, "because technology and the
industry has changed so much". The windows are now his three, all ending with
the last session before the amendment:

* **5y**, every halal name, 2021-12-20..2026-12-18;
* **3y**, every halal name, 2023-12-20..2026-12-18;
* **3y tech**, the names whose screen sector is semiconductors, software &
  internet or computer hardware, ranked among themselves and measured against
  their own average, 2023-12-20..2026-12-18.

That opens 2025-2026, which the house keeps sealed for its own forecasters
(``foresight.exam.SEALED``), at his request and for this rule only. No
untouched years remain for it: its confirmation is the record it keeps from
now on, on paper.

Reported, not judged: top 1, 2, 5 and 10; selling at 10:30, 11:00, 14:00 and
15:55 instead of noon; the gross figures; the three biggest LOSERS at 09:50
(the reversal); and IN_PLAY, the three risers whose 09:30-09:50 volume is the
largest multiple of their own over the 20 sessions before (the literature's
"stocks in play").
"""

from __future__ import annotations

import math
from collections import defaultdict, deque
from collections.abc import AsyncIterator, Iterable, Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, date, datetime, time, timedelta
from typing import Any, Final, Protocol

from sqlalchemy.ext.asyncio import AsyncEngine

from halal_trader.market_hours import MARKET_TZ, is_trading_day, previous_trading_day

BAR_MINUTES: Final = 5
SIGNAL: Final = time(9, 50)
NOON: Final = time(12, 0)
EXITS: Final = (time(10, 30), time(11, 0), NOON, time(14, 0), time(15, 55))
MIN_PRICE: Final = 5.0
MIN_DOLLARS: Final = 1_000_000.0
MAX_MOVE: Final = 3.0
COST_BUCKETS: Final = ((20_000_000.0, 0.0007), (5_000_000.0, 0.0015), (0.0, 0.0030))
TOPS: Final = (1, 2, 3, 5, 10)
PRIMARY_TOP: Final = 3
VOLUME_LOOKBACK: Final = 20
LAST: Final = date(2026, 12, 18)
WINDOWS: Final = {
    "5y": (date(2021, 12, 20), LAST),
    "3y": (date(2023, 12, 20), LAST),
    "3y tech": (date(2023, 12, 20), LAST),
}
TECH: Final = frozenset({"Semiconductors", "Software & internet", "Computer hardware"})
WARM_UP: Final = timedelta(days=35)  # 20+ sessions before the first, for relative volume
T_BAR: Final = 2.0
_OPEN: Final = time(9, 30)
_CLOSE: Final = time(16, 0)


class Bars(Protocol):
    async def minute_bars_many(
        self,
        symbols: Iterable[str],
        *,
        start: datetime,
        end: datetime,
        timeframe: Any,
        adjustment: Any,
    ) -> dict[str, list[dict[str, Any]]]: ...

    async def daily_bars(
        self, symbols: Iterable[str], *, start: date, end: date | None, adjustment: Any
    ) -> list[Any]: ...


@dataclass(frozen=True, slots=True)
class Name:
    """One symbol on one session, as the rule sees it at 09:50."""

    symbol: str
    move: float  # last trade before 09:50 over the previous close
    price: float  # that last trade
    dollars: float  # traded 09:30-09:50
    volume: float  # shares traded 09:30-09:50
    entry: float  # first trade at or after 09:50
    exits: dict[time, float]  # last trade before each exit time
    sector: str = ""

    @property
    def cost(self) -> float:
        return next(c for floor, c in COST_BUCKETS if self.dollars >= floor)

    def gross(self, at: time = NOON) -> float:
        return self.exits[at] / self.entry - 1

    def net(self, at: time = NOON) -> float:
        return self.gross(at) - 2 * self.cost


def name_of(
    symbol: str, raw: Iterable[Mapping[str, object]], previous_close: float, sector: str = ""
) -> Name | None:
    """One session's 5-minute bars as the rule reads them, or None if it cannot."""
    bars = [(b.at, b.open, b.close, b.volume) for b in regular_bars(raw)]
    end_by = _minus(SIGNAL)
    before = [b for b in bars if b[0] <= end_by]
    after = [b for b in bars if b[0] >= SIGNAL]
    if not before or not after or previous_close <= 0:
        return None
    exits: dict[time, float] = {}
    for at in EXITS:
        held = [b for b in after if b[0] <= _minus(at)]
        if not held:
            return None
        exits[at] = held[-1][2]
    price = before[-1][2]
    return Name(
        symbol=symbol,
        move=price / previous_close - 1,
        price=price,
        dollars=sum(c * v for _, _, c, v in before),
        volume=sum(v for *_, v in before),
        entry=after[0][1],
        exits=exits,
        sector=sector,
    )


@dataclass(frozen=True, slots=True)
class Bar:
    at: time  # its start, New York time
    open: float
    high: float
    low: float
    close: float
    volume: float


def regular_bars(raw: Iterable[Mapping[str, object]]) -> list[Bar]:
    """Alpaca's bars of one symbol and session, regular hours only, in order."""
    out = []
    for b in raw:
        at = datetime.fromisoformat(str(b["t"]).replace("Z", "+00:00")).astimezone(MARKET_TZ)
        if _OPEN <= at.time() < _CLOSE:
            o, c = float(str(b["o"])), float(str(b["c"]))
            out.append(
                Bar(
                    at.time(),
                    o,
                    float(str(b.get("h", max(o, c)))),
                    float(str(b.get("l", min(o, c)))),
                    c,
                    float(str(b["v"])),
                )
            )
    return sorted(out, key=lambda b: b.at)


def _minus(t: time) -> time:
    """The start of the last bar that ends by ``t``."""
    m = t.hour * 60 + t.minute - BAR_MINUTES
    return time(m // 60, m % 60)


def eligible(n: Name) -> bool:
    return n.price >= MIN_PRICE and n.dollars >= MIN_DOLLARS and n.move < MAX_MOVE


@dataclass(frozen=True, slots=True)
class Day:
    """One session: its eligible names and each name's relative volume, if known."""

    day: date
    names: list[Name]
    rvol: dict[str, float]

    def picks(self, group: str, top: int = PRIMARY_TOP) -> list[Name]:
        ranked = sorted(self.names, key=lambda n: (-n.move, n.symbol))
        if group == "TOP":
            return ranked[:top]
        if group == "LOSERS":
            return ranked[::-1][:top]
        if group == "IN_PLAY":
            risers = [n for n in ranked if n.move > 0 and n.symbol in self.rvol]
            return sorted(risers, key=lambda n: (-self.rvol[n.symbol], n.symbol))[:top]
        raise ValueError(group)

    def only(self, sectors: frozenset[str]) -> Day | None:
        """The same session among ``sectors`` alone, or None if none of them is eligible."""
        keep = [n for n in self.names if n.sector in sectors]
        return Day(self.day, keep, self.rvol) if keep else None

    def average(self, at: time = NOON) -> float:
        return sum(n.gross(at) for n in self.names) / len(self.names)


def days_of(sessions: Mapping[date, Mapping[str, Name]]) -> list[Day]:
    """Every session's eligible names, with relative volume from the 20 sessions before."""
    history: dict[str, deque[float]] = defaultdict(lambda: deque(maxlen=VOLUME_LOOKBACK))
    out: list[Day] = []
    for d in sorted(sessions):
        names = sessions[d]
        rvol = {}
        for s, n in names.items():
            h = history[s]
            if len(h) == VOLUME_LOOKBACK and sum(h) > 0:
                rvol[s] = n.volume / (sum(h) / VOLUME_LOOKBACK)
        keep = [n for n in names.values() if eligible(n)]
        if keep:
            out.append(Day(d, keep, rvol))
        for s, n in names.items():
            history[s].append(n.volume)
    return out


@dataclass(frozen=True, slots=True)
class Summary:
    label: str
    sessions: int
    mean: float  # mean of session means
    t: float
    hit: float  # share of sessions above zero
    growth: float  # $1 compounded, one trade a session
    worst: float


def summarise(label: str, values: Sequence[float]) -> Summary:
    if not values:
        return Summary(label, 0, math.nan, math.nan, math.nan, math.nan, math.nan)
    n = len(values)
    mu = sum(values) / n
    sd = math.sqrt(sum((v - mu) ** 2 for v in values) / (n - 1)) if n > 1 else 0.0
    growth = 1.0
    for v in values:
        growth *= 1 + v
    return Summary(
        label,
        n,
        mu,
        mu / (sd / math.sqrt(n)) if sd > 0 else math.nan,
        sum(v > 0 for v in values) / n,
        growth,
        min(values),
    )


def series(
    days: Iterable[Day],
    group: str,
    *,
    top: int = PRIMARY_TOP,
    at: time = NOON,
    net: bool = True,
    excess: bool = False,
) -> list[float]:
    """One value per session with ``top`` picks: their mean return, net or gross."""
    out = []
    for d in days:
        picks = d.picks(group, top)
        if len(picks) < top:
            continue
        r = sum(n.net(at) if net else n.gross(at) for n in picks) / top
        out.append(r - d.average(at) if excess else r)
    return out


def window(days: Iterable[Day], span: tuple[date, date]) -> list[Day]:
    return [d for d in days if span[0] <= d.day <= span[1]]


def verdict(s: Summary) -> str:
    """The pre-registered rule on one window's TOP3 net return."""
    if s.mean > 0 and s.t >= T_BAR:
        return "supported"
    if s.mean < 0 and s.t <= -T_BAR:
        return "refuted"
    return "inconclusive"


def windows(days: Sequence[Day]) -> dict[str, list[Day]]:
    """The operator's three windows; "tech" ones keep only the tech sectors."""
    out: dict[str, list[Day]] = {}
    for label, span in WINDOWS.items():
        inside = window(days, span)
        if label.endswith("tech"):
            inside = [t for d in inside if (t := d.only(TECH)) is not None]
        out[label] = inside
    return out


def table(days: Sequence[Day]) -> dict[str, Summary]:
    """Every line the report prints, for one window."""
    out: dict[str, Summary] = {}
    for top in TOPS:
        out[f"TOP{top} net"] = summarise(f"TOP{top} net", series(days, "TOP", top=top))
    out["TOP3 gross"] = summarise("TOP3 gross", series(days, "TOP", net=False))
    out["TOP3 vs average"] = summarise("TOP3 vs average", series(days, "TOP", excess=True))
    for at in EXITS:
        if at != NOON:
            label = f"TOP3 net, out {at:%H:%M}"
            out[label] = summarise(label, series(days, "TOP", at=at))
    out["LOSERS3 net"] = summarise("LOSERS3 net", series(days, "LOSERS"))
    out["IN_PLAY3 net"] = summarise("IN_PLAY3 net", series(days, "IN_PLAY"))
    out["average gross"] = summarise("average gross", [d.average() for d in days])
    return out


def universes(
    screens: Mapping[date, Mapping[str, str]], days: Iterable[date]
) -> dict[date, dict[str, str]]:
    """Each session's halal names on the newest screen dated before it, with their sectors."""
    dated = sorted(screens)
    out: dict[date, dict[str, str]] = {}
    for day in days:
        known = [d for d in dated if d < day]
        if known:
            out[day] = dict(sorted(screens[known[-1]].items()))
    return out


async def raw_sessions(
    engine: AsyncEngine, market: Bars, *, start: date, end: date, log: Any = None
) -> AsyncIterator[tuple[date, dict[str, tuple[str, float, list[dict[str, Any]]]]]]:
    """Each session in [start, end], in order: every halal name's sector, the
    previous session's close and its 5-minute bars, all split-adjusted."""
    from halal_trader.compliance.sectors import sector_of
    from halal_trader.halal.strict import all_screens

    screens = {
        d: {r.symbol: sector_of(r.sic_description) for r in rows if r.verdict == "halal"}
        for d, rows in (await all_screens(engine)).items()
    }
    days = [start + timedelta(days=i) for i in range((end - start).days + 1)]
    universe = universes(screens, (d for d in days if is_trading_day(d)))
    closes: dict[tuple[str, date], float] = {}
    loaded: tuple[date, date] | None = None
    for day in sorted(universe):
        symbols = universe[day]
        prev = previous_trading_day(day)
        if loaded is None or not loaded[0] <= prev <= loaded[1]:
            # a quarter of daily closes at a time, for every name of the period
            hi = min(prev + timedelta(days=92), end)
            names = sorted({s for d, u in universe.items() if prev <= d <= hi for s in u})
            for b in await market.daily_bars(names, start=prev, end=hi, adjustment="split"):
                closes[b.symbol, b.day] = b.close
            loaded = (prev, hi)
        raw = await market.minute_bars_many(
            symbols,
            start=datetime.combine(day, _OPEN, MARKET_TZ).astimezone(UTC),
            end=datetime.combine(day, _CLOSE, MARKET_TZ).astimezone(UTC),
            timeframe="5Min",
            adjustment="split",
        )
        out = {
            s: (symbols.get(s, ""), pc, rows)
            for s, rows in raw.items()
            if (pc := closes.get((s, prev))) is not None
        }
        if log is not None and day.month != prev.month:
            log(f"{day:%Y-%m}: {len(out)} of {len(symbols)} names")
        yield day, out


async def load(
    engine: AsyncEngine, market: Bars, *, start: date, end: date, log: Any = None
) -> dict[date, dict[str, Name]]:
    """Every session's names in [start, end], read day by day."""
    out: dict[date, dict[str, Name]] = {}
    async for day, names in raw_sessions(engine, market, start=start, end=end, log=log):
        out[day] = {
            s: n
            for s, (sector, pc, rows) in names.items()
            if (n := name_of(s, rows, pc, sector)) is not None
        }
    return out
