"""Ten years of daily bars as arrays: what the agent searches and tests ideas on.

Every name the strict screen has ever passed, its split- and dividend-adjusted
bars, and, for each day, whether the newest screen *of that day* held it halal.
So a test of 2019 buys what was halal in 2019, including companies since gone,
with two holes: nearly every company delisted before mid-2018, or since October
2022 (ABMD, SPLK, SGEN), is missing, because the list of stocks it was built from
had dropped them (data/universe.py). Takeovers and failures of those years are not
in any test.

A feature on day ``t`` uses bars up to ``t``'s close and nothing later; a test
buys at the next open (ideas.py). One caveat, stated to the model: early
screens are quarterly and use restated SEC figures.
"""

from __future__ import annotations

import logging
from collections import defaultdict
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta
from typing import Any, Final

import numpy as np
from numpy.typing import NDArray
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncEngine

from halal_trader.events.daily import filings_read, read_times
from halal_trader.events.stories import filing_session
from halal_trader.halal.sector_limits import cap_sector
from halal_trader.halal.strict import all_screens

logger = logging.getLogger(__name__)

Floats = NDArray[np.float32]
Bools = NDArray[np.bool_]

MARKET: Final = "SPY"
HALAL_INDEX: Final = "SPUS"
_BATCH = 60
# A ticker whose earlier bars are another company's: DLPH was Delphi Automotive (now
# Aptiv) until the spin-off that took its ticker, and read as an 82% fall that day.
BARS_FROM: Final[dict[str, date]] = {"DLPH": date(2017, 12, 5)}
SPLIT_SIZED: Final = 33.0  # %: the smallest usual split, 3 for 2, moves the price this far
# A quarterly report and an item 2.02 filing this close together are of the same quarter.
SAME_REPORT: Final = timedelta(days=14)
SAME_RELEASE: Final = timedelta(days=4)  # and this close, of the same announcement
# An annual report follows its results by up to two months. One with no item 2.02 filing
# before it is of a company that announces its results in some other way.
REPORT_AFTER_RESULTS: Final = timedelta(days=65)

# name -> what it means, in the words the model is given.
FEATURES: Final[dict[str, str]] = {
    "ret_1": "return of the last session, %",
    "ret_5": "return over 5 sessions, %",
    "ret_20": "return over 20 sessions, %",
    "ret_60": "return over 60 sessions, %",
    "ret_250": "return over 250 sessions, %",
    "rel_20": "ret_20 minus SPY's, percentage points",
    "rel_60": "ret_60 minus SPY's, percentage points",
    "from_high_250": "% below the highest high of 250 sessions (0 = at it, -20 = 20% below)",
    "vs_sma_50": "% above (+) or below (-) the 50-session average",
    "vs_sma_200": "% above (+) or below (-) the 200-session average",
    "rsi_14": "RSI over 14 sessions (simple averages), 0 to 100",
    "atr_pct": "average true range of 14 sessions, % of price",
    "volume_ratio": "the session's volume over its 20-session average",
    "gap": "open versus the close before, %",
    "dollar_volume": "average dollars traded a day over 20 sessions, millions",
    "days_since_results": "sessions since it last reported quarterly results (0 = the last "
    "close is the first after them; missing where none are on file)",
    "results_move": "its move against SPY in the session that reacted to those results, % "
    "(missing where only the date of its quarterly report is on file)",
}


def _rolling(x: Floats, n: int, how: Callable[..., Any]) -> Floats:
    """``how`` over each trailing window of ``n`` sessions; NaN until there are n."""
    out = np.full_like(x, np.nan)
    if x.shape[1] >= n:
        windows = np.lib.stride_tricks.sliding_window_view(x, n, axis=1)
        for row in range(x.shape[0]):  # a row at a time keeps the memory flat
            out[row, n - 1 :] = how(windows[row], axis=-1)
    return out


def _shift(x: Floats, n: int) -> Floats:
    """The value ``n`` sessions earlier."""
    out = np.full_like(x, np.nan)
    if x.shape[1] > n:
        out[:, n:] = x[:, :-n] if n else x
    return out


@dataclass
class Panel:
    days: list[date]
    symbols: list[str]
    open: Floats
    high: Floats
    low: Floats
    close: Floats
    volume: Floats
    halal: Bools  # on the screen known that day
    results: Bools  # the session reacted to its quarterly results
    sectors: list[str]
    # As traded that day. ``close`` is restated for every later split, so it says what a
    # share returned and not what it cost.
    raw_close: Floats | None = None
    company: list[int | None] = field(default_factory=list)  # its SEC number; [] unknown
    reported: Bools | None = None  # a quarterly report, and no notice of results before it
    filings_read: datetime | None = None  # when EDGAR was last read for nearly all of them
    read_at: dict[int, datetime] = field(default_factory=dict)  # and for each, by SEC number
    _cache: dict[str, Floats] = field(default_factory=dict, repr=False)

    def __post_init__(self) -> None:
        self.row = {s: i for i, s in enumerate(self.symbols)}

    @property
    def as_of(self) -> date:
        return self.days[-1]

    def ret(self, n: int) -> Floats:
        out: Floats = (self.close / _shift(self.close, n) - 1) * 100
        return out

    def feature(self, name: str) -> Floats:
        if name not in FEATURES:
            raise KeyError(name)
        if name not in self._cache:
            with np.errstate(all="ignore"):
                self._cache[name] = self._compute(name).astype(np.float32)
        return self._cache[name]

    def _compute(self, name: str) -> Any:
        c = self.close
        if name.startswith("ret_"):
            return self.ret(int(name[4:]))
        if name.startswith("rel_"):
            own = self.ret(int(name[4:]))
            return own - own[self.row[MARKET]]
        if name.startswith("vs_sma_"):
            return (c / _rolling(c, int(name[7:]), np.mean) - 1) * 100
        if name == "from_high_250":
            return (c / _rolling(self.high, 250, np.max) - 1) * 100
        if name == "rsi_14":
            change = c - _shift(c, 1)
            up = _rolling(np.maximum(change, 0), 14, np.mean)
            down = _rolling(np.maximum(-change, 0), 14, np.mean)
            total = up + down
            return np.where(total > 0, 100 * up / total, np.where(np.isnan(total), np.nan, 50))
        if name == "atr_pct":
            before = _shift(c, 1)
            true_range = np.maximum(
                self.high - self.low,
                np.maximum(np.abs(self.high - before), np.abs(self.low - before)),
            )
            return _rolling(true_range, 14, np.mean) / c * 100
        if name == "volume_ratio":
            return self.volume / _rolling(self.volume, 20, np.mean)
        if name == "gap":
            return (self.open / _shift(c, 1) - 1) * 100
        if name == "dollar_volume":
            return _rolling(c * self.volume, 20, np.mean) / 1e6
        age, move = self._since_results()
        return age if name == "days_since_results" else move

    def _since_results(self) -> tuple[Floats, Floats]:
        own = self.ret(1)
        against = own - own[self.row[MARKET]]
        age = np.full_like(self.close, np.nan)
        move = np.full_like(self.close, np.nan)
        last_age = np.full(len(self.symbols), np.nan, dtype=np.float32)
        last_move = np.full(len(self.symbols), np.nan, dtype=np.float32)
        for t in range(len(self.days)):
            now = self.results[:, t]
            only_filed = np.zeros_like(now) if self.reported is None else self.reported[:, t] & ~now
            last_age = np.where(now | only_filed, 0, last_age + 1).astype(np.float32)
            last_move = np.where(only_filed, np.nan, np.where(now, against[:, t], last_move))
            last_move = last_move.astype(np.float32)
            age[:, t], move[:, t] = last_age, last_move
        return age, move

    def lesser_class(self) -> Bools:
        """Where another share class of the same company was halal and traded more: a page or
        a ranking with one row a company leaves these out (GOOGL and GOOG are one)."""
        out = np.zeros(self.close.shape, dtype=np.bool_)
        rows: dict[int, list[int]] = defaultdict(list)
        for i, cik in enumerate(self.company):
            if cik is not None:
                rows[cik].append(i)
        for same in (r for r in rows.values() if len(r) > 1):
            traded = np.nan_to_num(self.feature("dollar_volume")[same]) * self.halal[same]
            best = np.argmax(traded, axis=0)  # the first of equals
            for k, i in enumerate(same):
                out[i] = (best != k) & (traded.max(axis=0) > 0)
        return out

    def classes(self, symbol: str) -> list[str]:
        """Every ticker of ``symbol``'s company, itself first: news and filings of one are
        often stored under another."""
        cik = self.company[self.row[symbol]] if self.company else None
        others = [s for s, c in zip(self.symbols, self.company, strict=False) if c == cik]
        return [symbol, *(s for s in others if s != symbol)] if cik is not None else [symbol]

    def last_price(self, symbol: str) -> float | None:
        """The price at the last stored close, as traded: what today's move is measured from."""
        prices = self.close if self.raw_close is None else self.raw_close
        value = float(prices[self.row[symbol], -1])
        return value if np.isfinite(value) else None

    def moved(self, symbol: str, price: float) -> float | None:
        """``price`` against the last stored close, %. None when it cannot be told: no close, or
        a jump so large that it is as likely a split this morning as a move."""
        if symbol not in self.row or not (before := self.last_price(symbol)):
            return None
        change = 100 * (price / before - 1)
        return change if abs(change) < SPLIT_SIZED else None

    def warm(self) -> None:
        """Compute every feature now (seconds of work; run it off the event loop)."""
        for name in FEATURES:
            self.feature(name)

    def latest(self, symbol: str) -> dict[str, float | None]:
        """Every feature of one name as of the last stored close."""
        i = self.row[symbol]
        out: dict[str, float | None] = {}
        for name in FEATURES:
            value = float(self.feature(name)[i, -1])
            out[name] = round(value, 2) if np.isfinite(value) else None
        return out


async def newest_bar_day(engine: AsyncEngine) -> date | None:
    async with engine.connect() as conn:
        value = (
            await conn.execute(
                text("SELECT max(day) FROM daily_bars WHERE adjustment = 'all' AND symbol = :s"),
                {"s": MARKET},
            )
        ).scalar()
    return value if isinstance(value, date) else None


def results_times(
    notices: Sequence[datetime], reports: Sequence[datetime]
) -> tuple[set[datetime], set[datetime]]:
    """When each quarter's results were first public, from a company's item 2.02 filings and
    its quarterly and annual reports; then the reports of quarters no 2.02 filing told of.

    It is the 2.02 filing, except where the report came first: some companies file it a day
    after the 10-Q, and the price had moved by then. One that follows both (monthly sales, a
    presentation) is no new report. The second set says when a company reported, late: it had
    announced the results elsewhere, on a day not known here.
    """
    told = set()
    for notice in notices:
        before = [r for r in reports if timedelta(0) < notice - r <= SAME_REPORT]
        if not before:
            told.add(notice)
            continue
        report = max(before)
        earlier = [report - n for n in notices if timedelta(0) <= report - n <= SAME_REPORT]
        released = any(gap <= SAME_RELEASE for gap in earlier)
        if not released and (not earlier or notice - report <= SAME_RELEASE):
            told.add(report)
    untold = {
        r
        for r in reports
        if not any(-SAME_REPORT <= r - n <= REPORT_AFTER_RESULTS for n in notices)
    }
    return told, untold


async def load_panel(engine: AsyncEngine) -> Panel:
    """Read it all: about 850 names by 2,600 sessions."""
    screens = await all_screens(engine)
    halal_on = {
        day: {r.symbol for r in rows if r.verdict == "halal"} for day, rows in screens.items()
    }
    sic = {r.symbol: r.sic_description for rows in screens.values() for r in rows}
    ever = sorted(set().union(*halal_on.values()) if halal_on else set())
    symbols = [*ever, *(s for s in (MARKET, HALAL_INDEX) if s not in ever)]
    read, read_at = await filings_read(engine), await read_times(engine)

    async with engine.connect() as conn:
        days = [
            r.day
            for r in await conn.execute(
                text(
                    "SELECT day FROM daily_bars WHERE symbol = :s AND adjustment = 'all' "
                    "ORDER BY day"
                ),
                {"s": MARKET},
            )
        ]
        if not days:
            raise RuntimeError("no daily bars are stored")
        column = {d: i for i, d in enumerate(days)}
        fields: dict[str, Floats] = {
            name: np.full((len(symbols), len(days)), np.nan, dtype=np.float32)
            for name in ("open", "high", "low", "close", "volume")
        }
        raw_close = np.full((len(symbols), len(days)), np.nan, dtype=np.float32)
        place = {s: i for i, s in enumerate(symbols)}
        for at in range(0, len(symbols), _BATCH):
            rows = await conn.execute(
                text(
                    "SELECT symbol, array_agg(day ORDER BY day) AS days, "
                    + ", ".join(f"array_agg({f}::real ORDER BY day) AS {f}" for f in fields)
                    + " FROM daily_bars WHERE adjustment = 'all' AND symbol = ANY(:s) "
                    "GROUP BY symbol"
                ),
                {"s": symbols[at : at + _BATCH]},
            )
            for bars in rows.mappings():
                keep = [(k, column[d]) for k, d in enumerate(bars["days"]) if d in column]
                if not keep:
                    continue
                source, target = (np.array(x) for x in zip(*keep, strict=True))
                for name, matrix in fields.items():
                    matrix[place[bars["symbol"]], target] = np.array(bars[name], np.float32)[source]
            for traded in await conn.execute(
                text(
                    "SELECT symbol, array_agg(day ORDER BY day) AS days, "
                    "array_agg(close::real ORDER BY day) AS close FROM daily_bars "
                    "WHERE adjustment = 'raw' AND symbol = ANY(:s) GROUP BY symbol"
                ),
                {"s": symbols[at : at + _BATCH]},
            ):
                for day, price in zip(traded.days, traded.close, strict=True):
                    if day in column:
                        raw_close[place[traded.symbol], column[day]] = price
        for symbol, first in BARS_FROM.items():
            if symbol in place:
                before = [i for i, d in enumerate(days) if d < first]
                for matrix in (*fields.values(), raw_close):
                    matrix[place[symbol], before] = np.nan

        ciks: dict[str, int] = {
            r.symbol: int(r.cik)
            for r in await conn.execute(
                text(
                    "SELECT DISTINCT ON (symbol) symbol, cik FROM halal_screen_current "
                    "WHERE cik IS NOT NULL AND symbol = ANY(:s) ORDER BY symbol, as_of DESC"
                ),
                {"s": symbols},
            )
        }
        notices: dict[str, list[datetime]] = defaultdict(list)
        reports: dict[str, list[datetime]] = defaultdict(list)
        for r in await conn.execute(
            text(
                "SELECT symbol, kind, published_at FROM events WHERE symbol = ANY(:s) "
                "AND (kind IN ('10-q', '10-k') "
                "OR (kind = '8-k' AND payload->'items' ? '2.02'))"
            ),
            {"s": symbols},
        ):
            (notices if r.kind == "8-k" else reports)[r.symbol].append(r.published_at)

    # A company's filings are stored under one of its tickers; each class reports with it.
    classes: dict[int, list[str]] = defaultdict(list)
    for symbol, cik in ciks.items():
        classes[cik].append(symbol)
    results, reported = (np.zeros((len(symbols), len(days)), dtype=np.bool_) for _ in range(2))
    for symbol in notices.keys() | reports.keys():
        same = [place[s] for s in classes.get(ciks.get(symbol, -1), [symbol])]
        told, untold = results_times(notices[symbol], reports[symbol])
        for times, marked in ((told, results), (untold, reported)):
            for at_time in times:
                if (t := column.get(filing_session(at_time))) is not None:
                    marked[same, t] = True

    halal = np.zeros((len(symbols), len(days)), dtype=np.bool_)
    ordered = sorted(halal_on)
    for k, as_of in enumerate(ordered):
        until = ordered[k + 1] if k + 1 < len(ordered) else date.max
        span = [i for i, d in enumerate(days) if as_of <= d < until]
        members = [place[s] for s in halal_on[as_of]]
        if span and members:
            halal[np.ix_(members, span)] = True

    panel = Panel(
        days=days,
        symbols=symbols,
        halal=halal,
        results=results,
        sectors=[cap_sector(s, sic.get(s)) for s in symbols],
        open=fields["open"],
        high=fields["high"],
        low=fields["low"],
        close=fields["close"],
        volume=fields["volume"],
        raw_close=np.where(np.isnan(raw_close), fields["close"], raw_close),
        company=[ciks.get(s) for s in symbols],
        reported=reported,
        filings_read=read,
        read_at=read_at,
    )
    logger.info("agent panel: %d names, %d sessions to %s", len(symbols), len(days), days[-1])
    return panel
