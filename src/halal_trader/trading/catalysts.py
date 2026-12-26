"""The day-trader's calendar: company filings and the economy's dates.

This module is the abstraction: the ``Catalyst`` record, the source protocol,
the ``StockCatalystFeed`` that merges sources, and the prompt formatter. The
sources live beside it: ``edgar_catalysts`` (8-K filings) and ``fred_catalysts``
(economic releases and the Fed's decisions).

Two kinds of thing, shown apart. A company's filing is one line, newest first. A
release that concerns the whole market is one line however many names are asked
about, with its day and hour, and stays until its day is over. Until 2026-12 a
release came once per name, undated and sorted ahead of everything, and filled
the whole block.
"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any, Protocol

from halal_trader.market_hours import MARKET_TZ, last_close, now_eastern

logger = logging.getLogger(__name__)

MACRO_KINDS = frozenset({"cpi", "nfp", "fomc", "gdp"})
_SOURCE_TIMEOUT_S = 90  # a look waits no longer for one source
_MACRO_DAYS = 7  # how far ahead a release is worth a line to somebody trading today


@dataclass(frozen=True)
class Catalyst:
    """A single time-stamped event for one symbol."""

    symbol: str
    kind: str  # "8-k:2.02", or one of MACRO_KINDS
    title: str
    timestamp: datetime
    sentiment: str = "neutral"  # "positive" | "negative" | "neutral"
    source: str = ""
    url: str = ""
    extra: dict[str, Any] = field(default_factory=dict)


class CatalystSource(Protocol):
    """Anything that can produce a list of recent catalysts on demand.

    A source may carry ``unread``: what it could not read in its last fetch, in
    words for the prompt.
    """

    async def fetch(self, symbols: Sequence[str]) -> list[Catalyst]: ...


class StockCatalystFeed:
    """Aggregates one or more :class:`CatalystSource`s into a single feed.

    Each source can fail independently: a flaky API shouldn't take out the
    others. ``unread`` then says what is missing, so that a source that did not
    answer is never shown as a quiet day.
    """

    def __init__(self, sources: Sequence[CatalystSource] | None = None) -> None:
        self._sources: list[CatalystSource] = list(sources or [])
        self.unread: list[str] = []

    async def fetch_all(self, symbols: Sequence[str]) -> list[Catalyst]:
        """Pull from every source, swallow per-source errors, return combined list."""
        self.unread = []
        if not self._sources or not symbols:
            return []
        out: list[Catalyst] = []
        for source in self._sources:
            try:
                async with asyncio.timeout(_SOURCE_TIMEOUT_S):
                    out.extend(await source.fetch(symbols))
            except Exception as e:  # noqa: BLE001 — never let a source crash the cycle
                logger.warning("Catalyst source %s failed: %r", type(source).__name__, e)
                self.unread.append(str(getattr(source, "label", type(source).__name__)))
                continue
            missing = getattr(source, "unread", None)
            if isinstance(missing, list):
                self.unread.extend(missing)
        out.sort(key=lambda c: c.timestamp, reverse=True)
        return out


def _utc(ts: datetime) -> datetime:
    return ts if ts.tzinfo is not None else ts.replace(tzinfo=UTC)


def _when(at: datetime, now: datetime) -> str:
    days = (at.date() - now.date()).days
    if days == 0:
        near = "today, already out" if at <= now else "today, still to come"
    else:
        near = "tomorrow" if days == 1 else f"in {days} days"
    return f"{at:%a} {at.day} {at:%b} {at:%H:%M} ET ({near})"


def format_catalysts_for_prompt(
    catalysts: Iterable[Catalyst],
    *,
    symbols: Sequence[str] | None = None,
    limit: int = 12,
    since: datetime | None = None,
    now: datetime | None = None,
    unread: Sequence[str] = (),
) -> str:
    """Company filings since ``since`` (default: the last close), then the market's
    dates in the coming week, then what could not be read."""
    now = (now or now_eastern()).astimezone(MARKET_TZ)
    since = (since or last_close(now)).astimezone(MARKET_TZ)
    wanted = {s.upper() for s in symbols} if symbols else None

    macro: dict[tuple[str, datetime], Catalyst] = {}
    # One filing under two tickers (GOOG, GOOGL) is one line.
    company: dict[tuple[object, ...], tuple[Catalyst, list[str]]] = {}
    for c in catalysts:
        if wanted is not None and c.symbol.upper() not in wanted and c.symbol != "*":
            continue
        at = _utc(c.timestamp).astimezone(MARKET_TZ)
        if c.kind in MACRO_KINDS:
            if 0 <= (at.date() - now.date()).days <= _MACRO_DAYS:
                macro.setdefault((c.kind, at), c)
            continue
        if not since <= at <= now:
            continue
        key = (c.extra.get("accession") or c.symbol.upper(), c.title, at)
        _, names = company.setdefault(key, (c, []))
        if c.symbol.upper() not in names:
            names.append(c.symbol.upper())

    lines = []
    newest = sorted(company.items(), key=lambda kv: _utc(kv[1][0].timestamp), reverse=True)
    for _, (c, names) in newest[:limit]:
        at = _utc(c.timestamp).astimezone(MARKET_TZ)
        about = f", {c.extra['about']}" if c.extra.get("about") else ""
        when = f"{at:%a} {at.day} {at:%b} {at:%H:%M} ET{about}"
        lines.append(f"  - [{', '.join(names)}] {c.title} ({when})")
    if len(newest) > limit:
        lines.append(f"  and {len(newest) - limit} older ones")
    if not lines:
        # A source names its own gap: "SEC filings", or "SEC filings of AMD, NVDA".
        missed = any(u.startswith("SEC filings") for u in unread)
        lines.append(
            "  none among those that could be read"
            if missed
            else f"  none since the close of {since:%a} {since.day} {since:%b}"
        )
    lines.insert(0, "Company filings (SEC 8-K) since the last close, newest first:")

    lines.append(f"The economy's dates in the next {_MACRO_DAYS} days, for the whole market:")
    dates = sorted(macro.items(), key=lambda kv: kv[0][1])
    lines += [f"  - {c.title}: {_when(at, now)}" for (_, at), c in dates] or ["  none known"]
    if unread:
        lines.append("Could not be read at this look, so not known: " + "; ".join(unread) + ".")
    return "\n".join(lines)
