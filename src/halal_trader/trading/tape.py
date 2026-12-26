"""What the whole market did today, for the day-trader's prompt.

The free plan serves the consolidated tape (SIP) only once it is 16 minutes old,
so everything here says how far it runs (``Tape.through``). The last trade shown
beside it is live, from one small exchange (IEX); its price is good, its volume
and its quote are not (OPERATOR_CONTEXT, 2026-12-24).

One read gives, for each name and for SPY: the sessions before today, today's
open, high, low and last price so far, the close of each finished quarter of an
hour, and today's volume against the usual for that time of day. That last one is
measured as ``research/intraday_entry.py`` measured it, because the prompt quotes
that test's result: a figure defined another way would be read as the tested one.

Prices are adjusted for splits, so a split overnight is not read as a crash.
A figure that could not be read is None, never nought.
"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from datetime import UTC, date, datetime, time, timedelta
from typing import Any, Protocol

from halal_trader.data.alpaca_market import Adjustment, DailyBar, IntradayFrame, parse_bar
from halal_trader.execution.alpaca_http import SIP_EMBARGO
from halal_trader.market_hours import (
    MARKET_OPEN,
    MARKET_TZ,
    effective_close_time,
    previous_trading_day,
)
from halal_trader.research.intraday_entry import (
    BAR_MINUTES,
    BENCHMARK,
    MOVE,
    VOLUME_LOOKBACK,
    WARM_UP,
    sessions_of,
)
from halal_trader.trading.bars import extract_bar_dicts

logger = logging.getLogger(__name__)

_DAYS_BACK = timedelta(days=14)  # calendar days holding the few sessions shown
_MINUTE = timedelta(minutes=1)
_USUAL_TIMEOUT_S = 30  # in a look; without it only the volume is not known


class Bars(Protocol):
    """The two reads of ``data.alpaca_market.AlpacaMarketData`` used here."""

    async def minute_bars_many(
        self,
        symbols: Iterable[str],
        *,
        start: datetime,
        end: datetime,
        timeframe: IntradayFrame = ...,
        adjustment: Adjustment = ...,
    ) -> dict[str, list[dict[str, Any]]]: ...

    async def daily_bars(
        self, symbols: Iterable[str], *, start: date, adjustment: Adjustment = ...
    ) -> list[DailyBar]: ...


@dataclass(frozen=True, slots=True)
class NameTape:
    """One name. ``days`` are the sessions before today, oldest first."""

    days: tuple[DailyBar, ...] = ()
    open: float | None = None
    high: float | None = None
    low: float | None = None
    last: float | None = None
    quarters: tuple[float | None, ...] = ()  # the last price at each finished quarter hour
    volume_ratio: float | None = None  # volume to the last finished quarter over the usual


@dataclass(frozen=True, slots=True)
class Tape:
    today: date
    through: datetime | None = None  # today's figures run to here; None: none yet, or not read
    unread: bool = False  # today's tape should be there and could not be read
    names: Mapping[str, NameTape] = field(default_factory=dict)

    def of(self, symbol: str) -> NameTape:
        return self.names.get(symbol.upper(), NameTape())

    def prev_close(self, symbol: str) -> float | None:
        """The close of the session before today; None when the newest one on hand
        is older (a move from two closes ago is not the day's)."""
        days = self.of(symbol).days
        if not days or days[-1].day != previous_trading_day(self.today):
            return None
        return days[-1].close

    def quarter(self) -> datetime | None:
        """The end of the last finished quarter of an hour."""
        if self.through is None:
            return None
        opened = datetime.combine(self.today, MARKET_OPEN, MARKET_TZ)
        done = finished_quarters(opened, self.through)
        return opened + done * timedelta(minutes=BAR_MINUTES) if done else None

    def chased(self, symbol: str, price: float | None) -> bool | None:
        """Is the name in the tested group, up more than 0.5% since today's open on
        more volume than usual? None when either half is not known."""
        name = self.of(symbol)
        if price is None or not name.open or name.volume_ratio is None:
            return None
        return price / name.open - 1 > MOVE and name.volume_ratio > 1


def finished_quarters(opened: datetime, through: datetime) -> int:
    return max(0, int((through - opened) / timedelta(minutes=BAR_MINUTES)))


def daily_from_payload(symbol: str, payload: Any, *, before: date) -> tuple[DailyBar, ...]:
    """A ``get_stock_bars`` answer as the sessions before ``before``."""
    out = []
    for raw in extract_bar_dicts(payload):
        try:
            bar = parse_bar(symbol, raw)
        except KeyError, TypeError, ValueError:
            continue
        if bar.day < before:
            out.append(bar)
    return tuple(sorted(out, key=lambda b: b.day))


def from_daily(bars: Mapping[str, Any], *, today: date, unread: bool = False) -> Tape:
    """A tape with only the sessions before today, from daily bars already fetched."""
    return Tape(
        today,
        unread=unread,
        names={
            s.upper(): NameTape(days=daily_from_payload(s, b, before=today))
            for s, b in bars.items()
        },
    )


def today_so_far(
    minutes: Sequence[Mapping[str, Any]], *, opened: datetime, through: datetime
) -> tuple[NameTape, float]:
    """Today's prices from minute bars, and the volume of the finished quarters."""
    bars = []
    for raw in minutes:
        start = datetime.fromisoformat(str(raw["t"]).replace("Z", "+00:00"))
        if opened <= start and start + _MINUTE <= through:
            bars.append((start, raw))
    if not bars:
        return NameTape(), 0.0
    bars.sort(key=lambda b: b[0])
    quarters: list[float | None] = []
    volume = 0.0
    for k in range(finished_quarters(opened, through)):
        end = opened + (k + 1) * timedelta(minutes=BAR_MINUTES)
        traded = [raw for start, raw in bars if start < end]
        quarters.append(float(traded[-1]["c"]) if traded else None)
        volume = sum(float(raw["v"]) for raw in traded)
    return (
        NameTape(
            open=float(bars[0][1]["o"]),
            high=max(float(raw["h"]) for _, raw in bars),
            low=min(float(raw["l"]) for _, raw in bars),
            last=float(bars[-1][1]["c"]),
            quarters=tuple(quarters),
        ),
        volume,
    )


@dataclass(frozen=True, slots=True)
class _Past[T]:
    """Something that does not change during a session, by symbol."""

    today: date
    symbols: frozenset[str]
    of: dict[str, T]

    def covers(self, wanted: frozenset[str], today: date) -> bool:
        return self.today == today and wanted <= self.symbols


class TapeReader:
    """Reads the tape at each look; the past is read once a day.

    The usual volume takes 45 days of bars, nearly 20 seconds, and no figure needs
    it before the first quarter hour can be read, at 10:00. So the first look leaves
    it, and :meth:`prepare` reads it once that look's decision is made.
    """

    def __init__(self, market: Bars) -> None:
        self._market = market
        self._days: _Past[tuple[DailyBar, ...]] | None = None
        self._usual: _Past[list[float]] | None = None
        self._last: tuple[frozenset[str], date] | None = None  # what the last look asked

    async def prepare(self) -> None:
        """Read what the coming looks will need, outside any look. Raises on failure."""
        if self._last is not None:
            await self._read_usual(*self._last)

    async def read(
        self, symbols: Iterable[str], *, now: datetime, daily: Mapping[str, Any]
    ) -> Tape:
        """The tape for ``symbols`` and SPY. ``daily`` (daily bars the cycle has
        already fetched) stands in for the sessions before when they can't be read."""
        now = now.astimezone(MARKET_TZ)
        today = now.date()
        wanted = frozenset(s.upper() for s in symbols) | {BENCHMARK}
        self._last = (wanted, today)
        tape = from_daily(daily, today=today)
        try:
            days = await self._read_days(wanted, today)
            names = dict(tape.names)
            names.update({s: NameTape(days=d) for s, d in days.items() if d})
            tape = replace(tape, names=names)
        except Exception as exc:  # noqa: BLE001 -- shown as not known; tried again next look
            logger.warning("The sessions before today could not be read: %r", exc)

        opened = datetime.combine(today, MARKET_OPEN, MARKET_TZ)
        closed = datetime.combine(today, effective_close_time(today), MARKET_TZ)
        newest = min(now - SIP_EMBARGO, closed - _MINUTE).replace(second=0, microsecond=0)
        if newest < opened:
            return tape  # nothing of today is readable yet
        through = newest + _MINUTE
        try:
            minutes = await self._market.minute_bars_many(
                wanted, start=opened, end=newest, timeframe="1Min", adjustment="split"
            )
        except Exception as exc:  # noqa: BLE001 -- shown as not known
            logger.warning("Today's tape could not be read: %r", exc)
            return replace(tape, unread=True)

        done = finished_quarters(opened, through)
        usual: dict[str, list[float]] = {}
        if done:
            try:
                async with asyncio.timeout(_USUAL_TIMEOUT_S):
                    usual = await self._read_usual(wanted, today)
            except Exception as exc:  # noqa: BLE001 -- shown as not known
                logger.warning("The usual volume could not be read: %r", exc)
        names = dict(tape.names)
        for symbol in wanted:
            so_far, volume = today_so_far(minutes.get(symbol, []), opened=opened, through=through)
            base = usual[symbol][done - 1] if done and symbol in usual else 0.0
            names[symbol] = replace(
                so_far,
                days=tape.of(symbol).days,
                volume_ratio=volume / base if base > 0 and so_far.open is not None else None,
            )
        return Tape(today, through=through, names=names)

    async def _read_days(
        self, wanted: frozenset[str], today: date
    ) -> dict[str, tuple[DailyBar, ...]]:
        """The few sessions before today, oldest first."""
        if self._days is None or not self._days.covers(wanted, today):
            days: dict[str, list[DailyBar]] = {}
            for bar in await self._market.daily_bars(
                wanted, start=today - _DAYS_BACK, adjustment="split"
            ):
                if bar.day < today:
                    days.setdefault(bar.symbol, []).append(bar)
            ordered = {s: tuple(sorted(b, key=lambda x: x.day)) for s, b in days.items()}
            self._days = _Past(today, wanted, ordered)
        return self._days.of

    async def _read_usual(self, wanted: frozenset[str], today: date) -> dict[str, list[float]]:
        """Each name's mean volume through the end of each quarter hour."""
        if self._usual is None or not self._usual.covers(wanted, today):
            quarters = await self._market.minute_bars_many(
                wanted,
                start=datetime.combine(today - WARM_UP, time(), UTC),
                end=datetime.combine(today, time(), MARKET_TZ),
                timeframe="15Min",
                adjustment="split",
            )
            usual = {}
            for symbol, raw in quarters.items():
                sessions = [s for d, s in sorted(sessions_of(raw).items()) if d < today]
                last = sessions[-VOLUME_LOOKBACK:]
                if len(last) == VOLUME_LOOKBACK:
                    usual[symbol] = [
                        sum(volumes) / VOLUME_LOOKBACK
                        for volumes in zip(*(s.cumvol for s in last), strict=True)
                    ]
            self._usual = _Past(today, wanted, usual)
        return self._usual.of
