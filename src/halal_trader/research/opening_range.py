"""Does the opening-range breakout on "stocks in play" work long-only on halal names?
(pre-registered 2026-12-20)

The operator's own idea (buy the top gainers at 09:50, sell at noon) was refuted
the same day (open_gainers.py): the picks do what the average halal stock does,
and the round trip is the loss. The one published intraday rule with a strong
record is Zarattini, Barbon and Aziz, "A Profitable Day Trading Strategy for the
U.S. Equity Market" (Swiss Finance Institute RP 24-98, 2024): trade only the
stocks whose first five minutes traded far more than usual, enter on a break of
that five-minute range in the direction of the first candle, stop at a tenth of
the daily range, out at the close. It trades both ways, with leverage. Here it
is tested long-only, unlevered, on the halal names, where a halal account can
follow it.

Pre-registered (written before any bar of it was looked at):

* **universe and bars:** as open_gainers.py: each session, the names the
  newest screen dated before it holds halal, Alpaca SIP 5-minute bars of the
  regular session and the previous close, split-adjusted;
* **history**, from the 14 sessions before (a name with fewer is skipped):
  ATR, the mean of the daily true range (the session's high and low from the
  bars, the previous close); the mean session volume; the mean volume of the
  first 5-minute bar;
* **eligible:** previous close >= $5, mean volume >= 1M shares, ATR >= $0.50;
* **in play:** relative volume = the first bar's volume over its 14-session
  mean, at least 1; the 20 eligible names with the highest are in play;
* **long only:** a name in play whose first bar closed above its open gets a
  buy stop at that bar's high. It fills at the first later bar whose high
  reaches it, at the higher of the level and that bar's open. The stop is
  the fill less a tenth of ATR. A bar whose low reaches the stop sells there
  (at its open if it opened below), the bar of the fill included: with
  5-minute bars which came first is unknown, so the worse is assumed. Else
  out at the close of the last bar;
* **cost**, one way, by mean daily dollars traded (mean volume x the
  previous close): 7 bps from $100M, 15 bps from $20M, else 30 bps;
* **account:** twenty equal slots a session; a slot without a trade stays in
  cash. A session's return is the sum of its trades' net returns over 20;
* **rule, the account's mean net return per session**, judged in each of the
  operator's windows on its own (open_gainers.WINDOWS: 5y, 3y, 3y tech, the
  last ranking and measuring the tech names among themselves): *supported*
  if > 0 with t >= 2; *refuted* if < 0 with t <= -2; else inconclusive.
  Early closes are kept: their last bar is the close.

Reported, not judged: per trade (count, mean net, hit rate), the gross
account, the same trades without the stop (out at the close), and with the
stop but out at noon.
"""

from __future__ import annotations

from collections import defaultdict, deque
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from datetime import date, time
from typing import Any, Final

from halal_trader.research import open_gainers as og

HISTORY: Final = 14
MIN_PRICE: Final = 5.0
MIN_VOLUME: Final = 1_000_000.0
MIN_ATR: Final = 0.50
MIN_RVOL: Final = 1.0
IN_PLAY: Final = 20
STOP_ATR: Final = 0.10
COST_BUCKETS: Final = ((100_000_000.0, 0.0007), (20_000_000.0, 0.0015), (0.0, 0.0030))
NOON: Final = time(12, 0)


@dataclass(frozen=True, slots=True)
class Trade:
    day: date
    symbol: str
    sector: str
    entry: float
    exit: float  # with the stop, out at the close
    exit_noon: float | None  # with the stop, out by noon; None if it filled after 11:55
    exit_hold: float  # no stop, out at the close
    stopped: bool
    cost: float  # one way

    def net(self, exit: float | None = None) -> float:
        return (self.exit if exit is None else exit) / self.entry - 1 - 2 * self.cost


@dataclass(frozen=True, slots=True)
class Candidate:
    """A name on one session, with what its history says before the open."""

    symbol: str
    sector: str
    bars: list[og.Bar]
    previous_close: float
    atr: float
    volume: float  # mean session volume
    rvol: float

    def eligible(self) -> bool:
        return (
            self.previous_close >= MIN_PRICE
            and self.volume >= MIN_VOLUME
            and self.atr >= MIN_ATR
            and self.rvol >= MIN_RVOL
        )

    @property
    def cost(self) -> float:
        dollars = self.volume * self.previous_close
        return next(c for floor, c in COST_BUCKETS if dollars >= floor)


def simulate(day: date, c: Candidate) -> Trade | None:
    """The long breakout of the first bar's high, if the first bar rose and it broke."""
    first, rest = c.bars[0], c.bars[1:]
    if first.close <= first.open:
        return None
    filled = next((i for i, b in enumerate(rest) if b.high >= first.high), None)
    if filled is None:
        return None
    entry = max(first.high, rest[filled].open)
    stop = entry - STOP_ATR * c.atr
    exit_close, stopped = _out(rest, filled, stop)
    noon = None
    if rest[filled].at < time(11, 55):
        noon, _ = _out(rest, filled, stop, until=NOON)
    return Trade(
        day=day,
        symbol=c.symbol,
        sector=c.sector,
        entry=entry,
        exit=exit_close,
        exit_noon=noon,
        exit_hold=rest[-1].close,
        stopped=stopped,
        cost=c.cost,
    )


def _out(
    bars: Sequence[og.Bar], filled: int, stop: float, *, until: time | None = None
) -> tuple[float, bool]:
    """Where a long filled in ``bars[filled]`` comes out: (price, stopped).

    The fill's own bar can stop it (the worse order is assumed). With ``until``
    it is sold at the close of the last bar that ends by then."""
    if bars[filled].low <= stop:
        return stop, True
    last = bars[filled].close
    for b in bars[filled + 1 :]:
        if until is not None and b.at >= until:
            return last, False
        if b.open <= stop:
            return b.open, True
        if b.low <= stop:
            return stop, True
        last = b.close
    return last, False


class History:
    """Each name's last 14 sessions: true range, volume, first-bar volume."""

    def __init__(self) -> None:
        self._tr: dict[str, deque[float]] = defaultdict(lambda: deque(maxlen=HISTORY))
        self._vol: dict[str, deque[float]] = defaultdict(lambda: deque(maxlen=HISTORY))
        self._first: dict[str, deque[float]] = defaultdict(lambda: deque(maxlen=HISTORY))

    def candidate(
        self, symbol: str, sector: str, bars: list[og.Bar], previous_close: float
    ) -> Candidate | None:
        if len(self._tr[symbol]) < HISTORY or not bars or bars[0].at != time(9, 30):
            return None
        first_mean = sum(self._first[symbol]) / HISTORY
        if first_mean <= 0:
            return None
        return Candidate(
            symbol=symbol,
            sector=sector,
            bars=bars,
            previous_close=previous_close,
            atr=sum(self._tr[symbol]) / HISTORY,
            volume=sum(self._vol[symbol]) / HISTORY,
            rvol=bars[0].volume / first_mean,
        )

    def add(self, symbol: str, bars: list[og.Bar], previous_close: float) -> None:
        if not bars or bars[0].at != time(9, 30):
            return
        high = max(b.high for b in bars)
        low = min(b.low for b in bars)
        self._tr[symbol].append(max(high, previous_close) - min(low, previous_close))
        self._vol[symbol].append(sum(b.volume for b in bars))
        self._first[symbol].append(bars[0].volume)


def in_play(
    candidates: Iterable[Candidate], sectors: frozenset[str] | None = None
) -> list[Candidate]:
    pool = [c for c in candidates if c.eligible() and (sectors is None or c.sector in sectors)]
    return sorted(pool, key=lambda c: (-c.rvol, c.symbol))[:IN_PLAY]


@dataclass(frozen=True, slots=True)
class Session:
    day: date
    trades: list[Trade]  # all, every sector
    tech: list[Trade]  # with the 20 in play chosen among the tech names


def session(
    day: date, history: History, names: Mapping[str, tuple[str, float, list[og.Bar]]]
) -> Session:
    """One session's trades, then its bars into the history."""
    cands = [
        c
        for s, (sector, pc, bars) in names.items()
        if (c := history.candidate(s, sector, bars, pc)) is not None
    ]
    trades = [t for c in in_play(cands) if (t := simulate(day, c)) is not None]
    tech = [t for c in in_play(cands, og.TECH) if (t := simulate(day, c)) is not None]
    for s, (_, pc, bars) in names.items():
        history.add(s, bars, pc)
    return Session(day, trades, tech)


def account(trades: Sequence[Trade], *, how: str = "net") -> float:
    """The session's return on twenty equal slots."""
    if how == "net":
        r = [t.net() for t in trades]
    elif how == "gross":
        r = [t.exit / t.entry - 1 for t in trades]
    elif how == "hold":
        r = [t.net(t.exit_hold) for t in trades]
    elif how == "noon":
        r = [t.net(t.exit_noon) for t in trades if t.exit_noon is not None]
    else:
        raise ValueError(how)
    return sum(r) / IN_PLAY


def table(sessions: Sequence[Session], *, tech: bool) -> dict[str, og.Summary]:
    def trades(s: Session) -> list[Trade]:
        return s.tech if tech else s.trades

    out = {
        f"account {how}": og.summarise(
            f"account {how}", [account(trades(s), how=how) for s in sessions]
        )
        for how in ("net", "gross", "hold", "noon")
    }
    every = [t.net() for s in sessions for t in trades(s)]
    out["per trade net"] = og.summarise("per trade net", every)
    return out


def windows(sessions: Sequence[Session]) -> dict[str, dict[str, og.Summary]]:
    out = {}
    for label, (a, b) in og.WINDOWS.items():
        inside = [s for s in sessions if a <= s.day <= b]
        out[label] = table(inside, tech=label.endswith("tech"))
    return out


async def run(engine: Any, market: og.Bars, log: Any = None) -> list[Session]:
    first = min(span[0] for span in og.WINDOWS.values())
    history = History()
    out = []
    async for day, names in og.raw_sessions(
        engine, market, start=first - og.WARM_UP, end=og.LAST, log=log
    ):
        parsed = {s: (sector, pc, og.regular_bars(rows)) for s, (sector, pc, rows) in names.items()}
        out.append(session(day, history, parsed))
    return out
