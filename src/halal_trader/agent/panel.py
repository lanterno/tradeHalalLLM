"""Ten years of daily bars as arrays: what the agent searches and tests ideas on.

Every name the strict screen has ever passed, its split- and dividend-adjusted
bars, and, for each day, whether the newest screen *of that day* held it halal.
So a test of 2019 buys what was halal in 2019, including companies since gone.

A feature on day ``t`` uses bars up to ``t``'s close and nothing later; a test
buys at the next open (ideas.py). One caveat, stated to the model: early
screens are quarterly and use restated SEC figures.
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import date
from typing import Any, Final

import numpy as np
from numpy.typing import NDArray
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncEngine

from halal_trader.events.stories import filing_session
from halal_trader.halal.sector_limits import cap_sector
from halal_trader.halal.strict import all_screens

logger = logging.getLogger(__name__)

Floats = NDArray[np.float32]
Bools = NDArray[np.bool_]

MARKET: Final = "SPY"
HALAL_INDEX: Final = "SPUS"
_BATCH = 60
_NEVER: Final = np.float32(999)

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
    "days_since_results": "sessions since it last reported quarterly results (0 = reacting today)",
    "results_move": "its move against SPY in the session that reacted to those results, %",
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
        age = np.full_like(self.close, _NEVER)
        move = np.full_like(self.close, np.nan)
        last_age = np.full(len(self.symbols), _NEVER, dtype=np.float32)
        last_move = np.full(len(self.symbols), np.nan, dtype=np.float32)
        for t in range(len(self.days)):
            now = self.results[:, t]
            last_age = np.where(now, 0, np.minimum(last_age + 1, _NEVER)).astype(np.float32)
            last_move = np.where(now, against[:, t], last_move).astype(np.float32)
            age[:, t], move[:, t] = last_age, last_move
        return age, move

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


async def load_panel(engine: AsyncEngine) -> Panel:
    """Read it all: about 850 names by 2,600 sessions."""
    screens = await all_screens(engine)
    halal_on = {
        day: {r.symbol for r in rows if r.verdict == "halal"} for day, rows in screens.items()
    }
    sic = {r.symbol: r.sic_description for rows in screens.values() for r in rows}
    ever = sorted(set().union(*halal_on.values()) if halal_on else set())
    symbols = [*ever, *(s for s in (MARKET, HALAL_INDEX) if s not in ever)]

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

        results = np.zeros((len(symbols), len(days)), dtype=np.bool_)
        for r in await conn.execute(
            text(
                "SELECT symbol, published_at FROM events WHERE kind = '8-k' "
                "AND payload->'items' ? '2.02' AND symbol = ANY(:s)"
            ),
            {"s": symbols},
        ):
            if (t := column.get(filing_session(r.published_at))) is not None:
                results[place[r.symbol], t] = True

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
    )
    logger.info("agent panel: %d names, %d sessions to %s", len(symbols), len(days), days[-1])
    return panel
