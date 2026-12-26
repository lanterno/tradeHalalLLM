"""The lab's sessions on disk: one file a session, every halal name's 5-minute bars.

A rule in the lab (lab/rules.py) is tested on years of sessions and then kept on
paper every day; both read these files, so a test takes seconds instead of a
crawl of Alpaca. A file holds, for each name the newest screen dated before the
session held halal: its sector and grade, the previous close, the regular
session's 78 five-minute bars (open, high, low, close, volume; NaN where a bar
has no trade), the minute of the first news or 8-K since the previous close,
and what its sessions before say (true range, volume, first-bar volume, the
volume usually traded by each bar). Prices are split-adjusted.

The files live in the data directory (``lab/days/YYYY-MM-DD.npz``), which only
the dashboard's container mounts: the lab runs there, so it needs no table and
no other container (docs/ARCHITECTURE.md).
"""

from __future__ import annotations

import logging
from collections import defaultdict, deque
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from datetime import date, datetime, time, timedelta
from pathlib import Path
from typing import Any, Final

import numpy as np
from numpy.typing import NDArray

from halal_trader.market_hours import MARKET_TZ

logger = logging.getLogger(__name__)

BARS: Final = 78  # 09:30 to 15:55, five minutes each
OPEN: Final = time(9, 30)
O, H, L, C, V = range(5)  # noqa: E741  (the columns: open, high, low, close, volume)
ATR_SESSIONS: Final = 14
USUAL_SESSIONS: Final = 20

F = NDArray[np.float64]


@dataclass(frozen=True)
class Day:
    """One session as the lab reads it; arrays share the order of ``symbols``."""

    day: date
    symbols: list[str]
    sectors: list[str]
    grades: list[str]
    prev: F  # the previous session's close
    bars: NDArray[np.float32]  # [n, 78, 5]
    news: F  # minutes after 09:30 of the first news since the previous close; NaN none
    atr: F  # mean true range of the 14 sessions before; NaN if fewer
    volume: F  # mean session volume of the 14 before
    first: F  # mean first-bar volume of the 14 before
    usual: NDArray[np.float32]  # [n, 78] mean volume traded by the end of each bar, 20 before

    def index(self) -> dict[str, int]:
        return {s: i for i, s in enumerate(self.symbols)}


def bar_index(ts: datetime) -> int | None:
    local = ts.astimezone(MARKET_TZ)
    minutes = (local.hour - OPEN.hour) * 60 + local.minute - OPEN.minute
    if minutes < 0 or minutes % 5:
        return None
    k = minutes // 5
    return k if k < BARS else None


def bars_array(raw: Iterable[Mapping[str, object]]) -> NDArray[np.float32]:
    """Alpaca's 5-minute bars of one session as a [78, 5] array, NaN where none."""
    out = np.full((BARS, 5), np.nan, dtype=np.float32)
    for b in raw:
        k = bar_index(datetime.fromisoformat(str(b["t"]).replace("Z", "+00:00")))
        if k is None:
            continue
        o, c = float(str(b["o"])), float(str(b["c"]))
        out[k] = (
            o,
            float(str(b.get("h", max(o, c)))),
            float(str(b.get("l", min(o, c)))),
            c,
            float(str(b["v"])),
        )
    return out


class History:
    """What each name's sessions before say, carried from one session to the next."""

    def __init__(self) -> None:
        self.tr: dict[str, deque[float]] = defaultdict(lambda: deque(maxlen=ATR_SESSIONS))
        self.vol: dict[str, deque[float]] = defaultdict(lambda: deque(maxlen=ATR_SESSIONS))
        self.first: dict[str, deque[float]] = defaultdict(lambda: deque(maxlen=ATR_SESSIONS))
        self.cum: dict[str, deque[NDArray[np.float32]]] = defaultdict(
            lambda: deque(maxlen=USUAL_SESSIONS)
        )

    def before(self, symbols: Sequence[str]) -> tuple[F, F, F, NDArray[np.float32]]:
        n = len(symbols)
        atr, vol, first = np.full(n, np.nan), np.full(n, np.nan), np.full(n, np.nan)
        usual = np.full((n, BARS), np.nan, dtype=np.float32)
        for i, s in enumerate(symbols):
            if len(self.tr[s]) == ATR_SESSIONS:
                atr[i] = sum(self.tr[s]) / ATR_SESSIONS
                vol[i] = sum(self.vol[s]) / ATR_SESSIONS
                first[i] = sum(self.first[s]) / ATR_SESSIONS
            if len(self.cum[s]) == USUAL_SESSIONS:
                usual[i] = np.mean(np.stack(self.cum[s]), axis=0)
        return atr, vol, first, usual

    def add(self, symbol: str, bars: NDArray[np.float32], prev: float) -> None:
        """One full session of ``symbol``; a session without its first bar is not counted."""
        if np.isnan(bars[0, O]):
            return
        traded = ~np.isnan(bars[:, C])
        high, low = float(np.nanmax(bars[:, H])), float(np.nanmin(bars[:, L]))
        self.tr[symbol].append(max(high, prev) - min(low, prev))
        self.vol[symbol].append(float(np.nansum(bars[:, V])))
        self.first[symbol].append(float(bars[0, V]))
        self.cum[symbol].append(np.cumsum(np.where(traded, bars[:, V], 0)).astype(np.float32))

    def feed(self, day: Day) -> None:
        for i, s in enumerate(day.symbols):
            self.add(s, day.bars[i], float(day.prev[i]))


def make_day(
    day: date,
    names: Mapping[str, tuple[str, str, float, NDArray[np.float32]]],
    news: Mapping[str, float],
    history: History,
) -> Day:
    """A session from each name's (sector, grade, previous close, bars) and its news."""
    symbols = sorted(names)
    atr, vol, first, usual = history.before(symbols)
    return Day(
        day=day,
        symbols=symbols,
        sectors=[names[s][0] for s in symbols],
        grades=[names[s][1] for s in symbols],
        prev=np.array([names[s][2] for s in symbols], dtype=np.float64),
        bars=np.stack([names[s][3] for s in symbols])
        if symbols
        else np.zeros((0, BARS, 5), np.float32),
        news=np.array([news.get(s, np.nan) for s in symbols], dtype=np.float64),
        atr=atr,
        volume=vol,
        first=first,
        usual=usual,
    )


def folder(data_dir: Path) -> Path:
    return data_dir / "lab" / "days"


def save(data_dir: Path, d: Day) -> Path:
    return write(folder(data_dir) / f"{d.day.isoformat()}.npz", d)


def write(path: Path, d: Day) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp.npz")
    np.savez_compressed(
        tmp,
        symbols=np.array(d.symbols, dtype="U12"),
        sectors=np.array(d.sectors, dtype="U40"),
        grades=np.array(d.grades, dtype="U2"),
        prev=d.prev,
        bars=d.bars,
        news=d.news,
        atr=d.atr,
        volume=d.volume,
        first=d.first,
        usual=d.usual,
    )
    tmp.replace(path)  # a reader never sees half a file
    return path


def load(path: Path) -> Day:
    with np.load(path) as z:
        return Day(
            day=date.fromisoformat(path.name[:10]),
            symbols=[str(s) for s in z["symbols"]],
            sectors=[str(s) for s in z["sectors"]],
            grades=[str(s) for s in z["grades"]],
            prev=z["prev"],
            bars=z["bars"],
            news=z["news"],
            atr=z["atr"],
            volume=z["volume"],
            first=z["first"],
            usual=z["usual"],
        )


def days(data_dir: Path, *, start: date | None = None, end: date | None = None) -> list[Path]:
    """The stored sessions in [start, end], oldest first."""
    out = []
    for p in sorted(folder(data_dir).glob("????-??-??.npz")):
        d = date.fromisoformat(p.name[:10])
        if (start is None or d >= start) and (end is None or d <= end):
            out.append(p)
    return out


def news_minutes(rows: Iterable[Any], day: date, previous: date) -> dict[str, float]:
    """Each symbol's first news or 8-K after ``previous``'s close, in minutes after
    ``day``'s 09:30 (negative before the open); rows are (symbol, published_at)."""
    since = datetime.combine(previous, time(16), MARKET_TZ)
    opens = datetime.combine(day, OPEN, MARKET_TZ)
    out: dict[str, float] = {}
    for symbol, at in rows:
        if at < since:
            continue
        m = (at - opens).total_seconds() / 60
        if symbol not in out or m < out[symbol]:
            out[symbol] = m
    return out


NEWS_SQL: Final = (
    "SELECT symbol, published_at FROM events WHERE kind IN ('news', '8-k') "
    "AND symbol = ANY(:s) AND published_at >= :a AND published_at < :b"
)


def news_window(day: date, previous: date) -> tuple[datetime, datetime]:
    return (
        datetime.combine(previous, time(16), MARKET_TZ),
        datetime.combine(day + timedelta(days=1), time(0), MARKET_TZ),
    )
