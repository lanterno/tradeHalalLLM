"""Render recent ``NewsEvent`` items into the strategy prompt's news block.

The stock cycle's ``FetchStockNewsStage`` pulls headlines per cycle from
the configured collector and passes them through
:func:`format_news_for_prompt`, which keeps the section compact.

Finnhub files one general article under every ticker it names. Until 2026-12 the
block was the newest six rows, so one article often took four of them and a
name's real story was gone within the hour, which the model read as "no news".
Now an article is one line with all its tickers, a company has at most two, and
each line carries its time.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Sequence
from datetime import UTC, datetime

from halal_trader.market_hours import MARKET_TZ, last_close, now_eastern
from halal_trader.sentiment.events import SHARE_CLASSES, NewsEvent

PER_COMPANY = 2


def _published(ev: NewsEvent) -> datetime | None:
    try:
        at = datetime.fromisoformat(ev.published_at.replace("Z", "+00:00"))
    except ValueError:
        return None
    return at if at.tzinfo is not None else at.replace(tzinfo=UTC)


def format_news_for_prompt(
    events: Sequence[NewsEvent],
    *,
    limit: int = 12,
    symbol_filter: Sequence[str] | None = None,
    since: datetime | None = None,
    now: datetime | None = None,
    unread: Sequence[str] = (),
) -> str:
    """The newest ``limit`` articles published since ``since`` (default: the last
    close), newest first; empty when there is none.

    An article is left out only when every company it names already has
    ``PER_COMPANY`` lines. ``symbol_filter`` keeps the tickers asked for, and
    articles that name none. ``unread`` names the tickers whose headlines could
    not be fetched: the block says so instead of looking like a quiet day.
    """
    since = since or last_close(now or now_eastern())
    wanted = {s.upper() for s in symbol_filter} if symbol_filter else None

    articles: dict[str, tuple[NewsEvent, datetime | None, list[str]]] = {}
    for ev in events:
        symbols = [s.upper() for s in ev.symbols]
        if symbols and wanted is not None:
            symbols = [s for s in symbols if s in wanted]
            if not symbols:
                continue
        at = _published(ev)
        if at is not None and at < since:
            continue
        key = " ".join(ev.title.casefold().split())
        _, _, named = articles.setdefault(key, (ev, at, []))
        named += [s for s in symbols if s not in named]

    lines: list[str] = []
    shown: Counter[str] = Counter()
    oldest = datetime.min.replace(tzinfo=UTC)
    for ev, at, named in sorted(articles.values(), key=lambda a: a[1] or oldest, reverse=True):
        companies = {SHARE_CLASSES.get(s, s) for s in named}
        if companies and all(shown[c] >= PER_COMPANY for c in companies):
            continue
        shown.update(companies)
        local = at.astimezone(MARKET_TZ) if at else None
        when = f"{local:%a} {local.day} {local:%b} {local:%H:%M} ET" if local else "time not known"
        tags = f"[{', '.join(named)}] " if named else ""
        lines.append(f"  - {tags}{ev.title.strip()} ({ev.source}, {when})")
        if len(lines) == limit:
            break
    if unread:
        lines.append("  Could not be read at this look, so not known: " + ", ".join(unread) + ".")
    return "\n".join(lines)
