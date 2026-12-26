"""Equities news collector — Yahoo Finance search endpoint, no API key.

Feeds the stock cycle's news block. Uses Finnhub's company-news endpoint
when a key is configured and Yahoo Finance's public
``v1/finance/search`` endpoint otherwise.

Design:

* No long-running reactor — the stocks cycle is 15-minute cadence so
  per-cycle pulls are cheap enough. ``fetch_news`` is async and
  batches a symbol list with bounded concurrency.
* Returns :class:`NewsEvent`, which ``FetchStockNewsStage`` renders via
  :func:`sentiment.feed.format_news_for_prompt`.
* Sentiment is classified per-headline via
  :func:`sentiment.headline_polarity.classify_headline` — a small
  curated lexicon. Yahoo's response has no polarity field;
  the classifier reads the headline string and emits
  ``"positive"`` / ``"negative"`` / ``"neutral"``.
* 10-minute per-symbol cache: shorter than the 15 minutes between looks,
  or every other look is shown the headlines of the one before.
"""

from __future__ import annotations

import logging
import time
from datetime import UTC, datetime
from typing import Any

import httpx

from halal_trader.market_hours import last_close, now_eastern
from halal_trader.sentiment import finnhub
from halal_trader.sentiment.events import NewsEvent
from halal_trader.sentiment.headline_polarity import classify_headline

logger = logging.getLogger(__name__)

# Yahoo's public search endpoint. The ``newsCount`` knob caps the news
# items returned per symbol; ``quotesCount=0`` keeps the response small
# since we don't want the quote panel.
_API_BASE = "https://query2.finance.yahoo.com/v1/finance/search"
_CACHE_TTL_S = 10 * 60  # under the 15-min cadence, so each look asks again
_DEFAULT_NEWS_PER_SYMBOL = 5
_HTTP_TIMEOUT_S = 5.0  # a look waits for this, up to the breaker's five times
# Yahoo blocks Python's default user-agent. A plain browser UA is the
# minimum that gets a 200 back.
_UA = (
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
    "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0 Safari/537.36"
)


_BREAKER_THRESHOLD = 5  # consecutive failures before silencing
_BREAKER_REST_S = 30 * 60  # how long Finnhub is left alone once silenced

# Finnhub's per-symbol company-news endpoint. Free tier: 60 calls/min,
# enough for our 10-symbol universe at a 15-min cadence (~40 calls/h).
# Drop-in replacement for the Yahoo search endpoint which started 429-ing
# within minutes of the morning cycle on 2026-05-21.


class StockNewsCollector:
    """Per-symbol news fetcher backed by Yahoo Finance search.

    Returns :class:`NewsEvent` objects for
    :func:`sentiment.feed.format_news_for_prompt`. Cache is bounded by
    symbol+TTL — repeated calls within the TTL window hit memory only.

    Session-level circuit breaker: after ``_BREAKER_THRESHOLD``
    consecutive failures (Yahoo's search endpoint returns 429 once the
    per-IP allowance is spent and doesn't recover until the next day),
    the collector stops calling for the rest of the process lifetime.
    """

    def __init__(
        self,
        *,
        news_per_symbol: int = _DEFAULT_NEWS_PER_SYMBOL,
        cache_ttl_seconds: int = _CACHE_TTL_S,
    ) -> None:
        self._news_per_symbol = news_per_symbol
        self._cache_ttl = cache_ttl_seconds
        self._cache: dict[str, tuple[float, list[NewsEvent]]] = {}
        self._client: httpx.AsyncClient | None = None
        self._consecutive_failures: int = 0
        self._circuit_open: bool = False
        self.unread: list[str] = []  # the symbols the last fetch got no answer for

    async def _http(self) -> httpx.AsyncClient:
        if self._client is None:
            self._client = httpx.AsyncClient(
                timeout=_HTTP_TIMEOUT_S,
                headers={"User-Agent": _UA},
            )
        return self._client

    async def close(self) -> None:
        if self._client is not None:
            await self._client.aclose()
            self._client = None

    async def fetch_for_symbols(self, symbols: list[str]) -> list[NewsEvent]:
        """Return up to ``news_per_symbol`` recent news items per symbol.

        Failures (network, parse, malformed Yahoo response) degrade to
        an empty list for that symbol — never raises. The aggregate
        result is concatenated and sorted newest-first.
        """
        out: list[NewsEvent] = []
        self.unread = []
        for sym in symbols:
            try:
                out.extend(await self._fetch_one(sym))
            except Exception as exc:  # noqa: BLE001
                logger.debug("Yahoo news fetch failed for %s: %r", sym, exc)
                self.unread.append(sym)
        # Newest first. ``published_at`` is an ISO 8601 string from Yahoo;
        # lexical sort is correct.
        out.sort(key=lambda e: e.published_at, reverse=True)
        return out

    async def _fetch_one(self, symbol: str) -> list[NewsEvent]:
        sym = symbol.upper()
        now = time.monotonic()
        cached = self._cache.get(sym)
        if cached is not None and now - cached[0] < self._cache_ttl:
            return cached[1]
        if self._circuit_open:
            self.unread.append(sym)
            return []

        client = await self._http()
        params: dict[str, str | int] = {
            "q": sym,
            "newsCount": self._news_per_symbol,
            "quotesCount": 0,
            "lang": "en-US",
            "region": "US",
        }
        try:
            r = await client.get(_API_BASE, params=params)
            r.raise_for_status()
            data = r.json()
        except Exception as exc:  # noqa: BLE001
            logger.debug("Yahoo news request failed for %s: %r", sym, exc)
            self._consecutive_failures += 1
            if not self._circuit_open and self._consecutive_failures >= _BREAKER_THRESHOLD:
                self._circuit_open = True
                logger.warning(
                    "Yahoo news circuit breaker OPEN after %d consecutive "
                    "failures — silencing for the rest of this process.",
                    self._consecutive_failures,
                )
            self.unread.append(sym)
            return []

        if self._consecutive_failures or self._circuit_open:
            logger.info(
                "Yahoo news recovered after %d failures",
                self._consecutive_failures,
            )
        self._consecutive_failures = 0
        self._circuit_open = False
        events = _parse_news_payload(sym, data)
        self._cache[sym] = (now, events)
        return events


class FinnhubNewsCollector:
    """Finnhub company-news collector — same interface as :class:`StockNewsCollector`
    so the composition root can swap them based on whether the API key
    is configured.

    Free-tier limits (60 req/min) are generous compared to the bot's
    actual demand (~40 req/h on a 15-min cycle × 10 symbols), so the
    rate-limit failure mode that killed Yahoo is unlikely here.
    After five failures in a row it is left alone for half an hour, then
    asked again. ``unread`` names the symbols the last fetch got no answer
    for, so the prompt can say so.
    """

    def __init__(
        self,
        *,
        api_key: str,
        news_per_symbol: int = _DEFAULT_NEWS_PER_SYMBOL,
        cache_ttl_seconds: int = _CACHE_TTL_S,
    ) -> None:
        self._api_key = api_key
        self._news_per_symbol = news_per_symbol
        self._cache_ttl = cache_ttl_seconds
        self._cache: dict[str, tuple[float, list[NewsEvent]]] = {}
        self._client: httpx.AsyncClient | None = None
        self._consecutive_failures: int = 0
        self._silent_until: float = 0.0
        self.unread: list[str] = []  # the symbols the last fetch got no answer for

    async def _http(self) -> httpx.AsyncClient:
        if self._client is None:
            self._client = httpx.AsyncClient(timeout=_HTTP_TIMEOUT_S)
        return self._client

    async def close(self) -> None:
        if self._client is not None:
            await self._client.aclose()
            self._client = None

    async def fetch_for_symbols(self, symbols: list[str]) -> list[NewsEvent]:
        out: list[NewsEvent] = []
        self.unread = []
        for sym in symbols:
            try:
                out.extend(await self._fetch_one(sym))
            except Exception as exc:  # noqa: BLE001
                logger.debug("Finnhub news fetch failed for %s: %r", sym, exc)
                self.unread.append(sym)
        out.sort(key=lambda e: e.published_at, reverse=True)
        return out

    async def _fetch_one(self, symbol: str) -> list[NewsEvent]:

        sym = symbol.upper()
        now_t = time.monotonic()
        cached = self._cache.get(sym)
        if cached is not None and now_t - cached[0] < self._cache_ttl:
            return cached[1]
        if now_t < self._silent_until:
            self.unread.append(sym)
            return []

        client = await self._http()
        try:
            # Back to the last close, over a weekend or a holiday too.
            back = datetime.now(UTC).date() - last_close(now_eastern()).date()
            data = await finnhub.company_news(client, self._api_key, sym, days=max(1, back.days))
        except Exception as exc:  # noqa: BLE001
            logger.debug("Finnhub news request failed for %s: %r", sym, exc)
            self._consecutive_failures += 1
            if self._consecutive_failures >= _BREAKER_THRESHOLD:
                self._silent_until = now_t + _BREAKER_REST_S
                logger.warning(
                    "Finnhub news circuit breaker OPEN after %d consecutive "
                    "failures — asking again in half an hour.",
                    self._consecutive_failures,
                )
            self.unread.append(sym)
            return []

        if self._consecutive_failures:
            logger.info(
                "Finnhub news recovered after %d failures",
                self._consecutive_failures,
            )
        self._consecutive_failures = 0
        events = _parse_finnhub_payload(sym, data, limit=self._news_per_symbol)
        self._cache[sym] = (now_t, events)
        return events


def _parse_finnhub_payload(symbol: str, payload: Any, *, limit: int) -> list[NewsEvent]:
    """Finnhub returns ``[{"headline": str, "source": str, "url": str,
    "datetime": int (epoch s), "summary": str}, ...]`` — a bare list,
    not a wrapped object. The newest ``limit`` are kept, whatever order they came in."""
    if not isinstance(payload, list):
        return []
    payload = sorted(
        (item for item in payload if isinstance(item, dict)),
        key=lambda item: item["datetime"] if isinstance(item.get("datetime"), (int, float)) else 0,
        reverse=True,
    )
    out: list[NewsEvent] = []
    for item in payload[:limit]:
        title = item.get("headline")
        url = item.get("url")
        source = item.get("source") or "Finnhub"
        ts = item.get("datetime")
        if not isinstance(title, str) or not isinstance(url, str) or not title.strip():
            continue
        published = _epoch_to_iso(ts) if isinstance(ts, (int, float)) else ""
        clean_title = title.strip()
        out.append(
            NewsEvent(
                title=clean_title,
                source=source,
                url=url,
                published_at=published,
                sentiment=classify_headline(clean_title),
                # Without this the prompt could not say which ticker a
                # headline is about, and symbol_filter passed everything.
                symbols=[symbol.upper()],
            )
        )
    return out


def _parse_news_payload(symbol: str, payload: dict[str, Any]) -> list[NewsEvent]:
    """Map Yahoo's ``news[]`` array onto :class:`NewsEvent`.

    The Yahoo response shape (partial — only the fields we read):
    ``{"news": [{"title": str, "publisher": str, "link": str,
    "providerPublishTime": int (epoch s)}]}``. Items missing required
    fields are skipped silently — the upstream API occasionally
    returns sponsored entries with a different shape.
    """
    items = payload.get("news") or []
    out: list[NewsEvent] = []
    for item in items:
        title = item.get("title")
        link = item.get("link")
        publisher = item.get("publisher") or "Yahoo Finance"
        ts = item.get("providerPublishTime")
        if not isinstance(title, str) or not isinstance(link, str):
            continue
        # Yahoo's timestamp is epoch seconds. Render as ISO 8601 so the
        # downstream lexical-sort + formatter work the same as the
        # Finnhub path.
        published = _epoch_to_iso(ts) if isinstance(ts, (int, float)) else ""
        clean_title = title.strip()
        out.append(
            NewsEvent(
                title=clean_title,
                source=publisher,
                url=link,
                published_at=published,
                sentiment=classify_headline(clean_title),
                symbols=[symbol],
                importance="normal",
            )
        )
    return out


def _epoch_to_iso(ts: float) -> str:
    """Convert an epoch-seconds timestamp to ISO 8601 UTC."""
    return datetime.fromtimestamp(ts, tz=UTC).isoformat()
