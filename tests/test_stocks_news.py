"""Tests for the Yahoo Finance equities news collector + cycle stage."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from unittest.mock import AsyncMock, MagicMock

import httpx
import pytest

from halal_trader.core.cycle_pipeline import CycleState
from halal_trader.core.cycle_stages import FetchStockNewsStage
from halal_trader.market_hours import MARKET_TZ
from halal_trader.sentiment.events import NewsEvent
from halal_trader.sentiment.stocks_news import (
    StockNewsCollector,
    _epoch_to_iso,
    _parse_news_payload,
)

# ── Payload parsing ────────────────────────────────────────────


def test_parse_news_payload_maps_yahoo_shape_to_news_event():
    """Yahoo's ``news[]`` items become :class:`NewsEvent` with the
    expected field mapping."""
    payload = {
        "news": [
            {
                "title": "AAPL beats Q4 expectations",
                "publisher": "Reuters",
                "link": "https://news.example/aapl-q4",
                "providerPublishTime": 1715000000,
            }
        ]
    }
    events = _parse_news_payload("AAPL", payload)
    assert len(events) == 1
    ev = events[0]
    assert ev.title == "AAPL beats Q4 expectations"
    assert ev.source == "Reuters"
    assert ev.url == "https://news.example/aapl-q4"
    assert ev.symbols == ["AAPL"]
    # "beats" is in the positive lexicon — the per-headline classifier
    # picks it up and overrides the legacy hardcoded "neutral".
    assert ev.sentiment == "positive"
    assert ev.importance == "normal"
    # ISO 8601 UTC.
    assert ev.published_at.startswith("2024-05-06T")
    assert ev.published_at.endswith("+00:00")


def test_parse_news_payload_drops_items_missing_required_fields():
    """Sponsored entries / malformed items without title or link are
    silently dropped — the cycle must not fail because of a bad
    response."""
    payload = {
        "news": [
            {"publisher": "Sponsor", "link": "https://ad.example/x"},  # no title
            {"title": "AAPL up", "publisher": "Reuters"},  # no link
            {
                "title": "Valid",
                "link": "https://news.example/v",
                "publisher": "AP",
                "providerPublishTime": 1715000000,
            },
        ]
    }
    events = _parse_news_payload("AAPL", payload)
    assert [e.title for e in events] == ["Valid"]


def test_parse_news_payload_handles_missing_publisher_with_fallback():
    """A news item without ``publisher`` falls back to a generic
    ``Yahoo Finance`` label instead of crashing the parse."""
    payload = {
        "news": [
            {
                "title": "TSLA recall",
                "link": "https://news.example/tsla",
                "providerPublishTime": 1715000000,
            }
        ]
    }
    events = _parse_news_payload("TSLA", payload)
    assert events[0].source == "Yahoo Finance"


def test_parse_news_payload_handles_empty_response():
    assert _parse_news_payload("AAPL", {}) == []
    assert _parse_news_payload("AAPL", {"news": []}) == []


def test_parse_news_payload_handles_missing_timestamp():
    """``providerPublishTime`` can be missing — leave ``published_at``
    empty so downstream lexical sort de-prioritises it."""
    payload = {
        "news": [
            {
                "title": "MSFT investor day",
                "publisher": "Reuters",
                "link": "https://news.example/msft",
            }
        ]
    }
    events = _parse_news_payload("MSFT", payload)
    assert events[0].published_at == ""


def test_epoch_to_iso_is_utc():
    assert _epoch_to_iso(1715000000).endswith("+00:00")


# ── Collector cache + fetch_for_symbols ──────────────────────────


@pytest.mark.asyncio
async def test_fetch_for_symbols_sorts_newest_first(monkeypatch):
    """Aggregated results across symbols sort newest first so the
    LLM prompt's ``limit=6`` keeps the most relevant headlines."""
    collector = StockNewsCollector()

    async def fake_fetch(self, symbol):
        return {
            "AAPL": [
                NewsEvent(
                    title="old AAPL",
                    source="A",
                    url="u",
                    published_at="2024-01-01T00:00:00+00:00",
                    sentiment="neutral",
                    symbols=["AAPL"],
                )
            ],
            "MSFT": [
                NewsEvent(
                    title="new MSFT",
                    source="B",
                    url="u",
                    published_at="2024-06-01T00:00:00+00:00",
                    sentiment="neutral",
                    symbols=["MSFT"],
                )
            ],
        }.get(symbol, [])

    monkeypatch.setattr(StockNewsCollector, "_fetch_one", fake_fetch)
    events = await collector.fetch_for_symbols(["AAPL", "MSFT"])
    assert [e.title for e in events] == ["new MSFT", "old AAPL"]


@pytest.mark.asyncio
async def test_fetch_for_symbols_swallows_per_symbol_failure(monkeypatch):
    """A failing fetch for one symbol must not abort the whole pass —
    other symbols' results still flow through."""
    collector = StockNewsCollector()

    async def fake_fetch(self, symbol):
        if symbol == "AAPL":
            raise RuntimeError("Yahoo 503")
        return [
            NewsEvent(
                title=f"{symbol} news",
                source="A",
                url="u",
                published_at="2024-06-01T00:00:00+00:00",
                sentiment="neutral",
                symbols=[symbol],
            )
        ]

    monkeypatch.setattr(StockNewsCollector, "_fetch_one", fake_fetch)
    events = await collector.fetch_for_symbols(["AAPL", "MSFT"])
    assert [e.title for e in events] == ["MSFT news"]  # AAPL silently dropped


# ── FetchStockNewsStage ──────────────────────────────────────────


@pytest.mark.asyncio
async def test_fetch_stock_news_stage_no_collector_is_no_op():
    """``news_collector=None`` is the dev / no-network path — the stage
    must yield an empty news_text without raising."""
    stage = FetchStockNewsStage(news_collector=None)
    state = CycleState(halal_pairs=["AAPL", "MSFT"])
    out = await stage.run(state)
    assert out.news_text == ""


@pytest.mark.asyncio
async def test_fetch_stock_news_stage_empty_universe_is_no_op():
    """Empty ``halal_pairs`` — skip the fetch (no point querying for
    no symbols)."""
    collector = MagicMock()
    collector.fetch_for_symbols = AsyncMock()
    stage = FetchStockNewsStage(news_collector=collector)
    state = CycleState(halal_pairs=[])
    out = await stage.run(state)
    assert out.news_text == ""
    collector.fetch_for_symbols.assert_not_awaited()


@pytest.mark.asyncio
async def test_fetch_stock_news_stage_renders_events():
    """Happy path: collector returns events, the stage runs them
    through :func:`format_news_for_prompt`."""
    collector = MagicMock()
    collector.fetch_for_symbols = AsyncMock(
        return_value=[
            NewsEvent(
                title="AAPL Q4 beat",
                source="Reuters",
                url="u",
                published_at=datetime.now(UTC).isoformat(),
                sentiment="positive",
                symbols=["AAPL"],
                importance="hot",
            )
        ]
    )
    stage = FetchStockNewsStage(news_collector=collector)
    state = CycleState(halal_pairs=["AAPL"])
    out = await stage.run(state)
    assert "[AAPL] AAPL Q4 beat (Reuters, " in out.news_text


@pytest.mark.asyncio
async def test_fetch_stock_news_stage_swallows_collector_failure():
    """Network blip in the collector must not abort the cycle — the
    stage logs and emits an empty block."""
    collector = MagicMock()
    collector.fetch_for_symbols = AsyncMock(side_effect=RuntimeError("Yahoo 502"))
    stage = FetchStockNewsStage(news_collector=collector)
    state = CycleState(halal_pairs=["AAPL"])
    out = await stage.run(state)
    assert "not known" in out.news_text  # and never "no news"


def test_the_prompt_gets_the_newest_headlines_tagged_with_their_ticker() -> None:
    """Regression: the stock collector sorts newest-first and the formatter
    kept the LAST N, so the LLM saw the stalest headlines, and Finnhub events
    carried no ticker."""
    from halal_trader.sentiment.feed import format_news_for_prompt
    from halal_trader.sentiment.stocks_news import _parse_finnhub_payload

    def payload(sym: str) -> list[dict]:
        base = 1790870400  # 2026-10-01T16:00Z
        return [
            {
                "headline": f"{sym} news {h}h ago",
                "url": f"https://x/{sym}/{h}",
                "datetime": base - h * 3600,
                "source": "wire",
            }
            for h in range(5)
        ]

    events = _parse_finnhub_payload("AAPL", payload("AAPL"), limit=10) + _parse_finnhub_payload(
        "MSFT", payload("MSFT"), limit=10
    )
    events.sort(key=lambda e: e.published_at, reverse=True)  # what the collector does

    now = datetime(2026, 10, 1, 12, 30, tzinfo=MARKET_TZ)
    block = format_news_for_prompt(events, limit=4, now=now)

    assert "news 0h ago" in block and "news 1h ago" in block
    assert "news 4h ago" not in block  # the stalest are the ones dropped
    assert "[AAPL]" in block and "[MSFT]" in block
    assert "[MSFT]" not in format_news_for_prompt(events, limit=10, symbol_filter=["AAPL"], now=now)


def test_the_newest_articles_are_taken_whatever_order_finnhub_sends() -> None:
    from halal_trader.sentiment.stocks_news import _parse_finnhub_payload

    raw = [{"headline": f"n{i}", "url": "u", "datetime": 1790870400 + i * 60} for i in range(9)]
    kept = _parse_finnhub_payload("AAPL", raw, limit=2)
    assert [e.title for e in kept] == ["n8", "n7"]


async def test_finnhub_reaches_back_to_the_last_close_and_names_what_failed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from halal_trader.sentiment import finnhub, stocks_news

    asked: dict[str, int] = {}

    async def company_news(client, key, symbol, *, days=1, today=None):
        asked[symbol] = days
        if symbol == "AMD":
            raise httpx.ConnectError("down")
        return []

    monkeypatch.setattr(finnhub, "company_news", company_news)
    # The close four days before today, as after a long weekend.
    back = datetime.now(UTC) - timedelta(days=4)
    monkeypatch.setattr(stocks_news, "last_close", lambda now: back)
    collector = stocks_news.FinnhubNewsCollector(api_key="k")
    assert await collector.fetch_for_symbols(["AAPL", "AMD"]) == []
    assert asked == {"AAPL": 4, "AMD": 4}
    assert collector.unread == ["AMD"]
    await collector.close()


async def test_finnhub_is_asked_again_after_a_rest(monkeypatch: pytest.MonkeyPatch) -> None:
    """Five failures used to silence the news until the bot restarted, as "no news"."""
    from halal_trader.sentiment import finnhub, stocks_news

    calls = 0

    async def company_news(*_: object, **__: object) -> list[dict]:
        nonlocal calls
        calls += 1
        raise httpx.ConnectError("down")

    monkeypatch.setattr(finnhub, "company_news", company_news)
    collector = stocks_news.FinnhubNewsCollector(api_key="k")
    names = [f"S{i}" for i in range(8)]
    await collector.fetch_for_symbols(names)
    assert calls == 5 and collector.unread == names
    collector._silent_until -= stocks_news._BREAKER_REST_S + 1
    await collector.fetch_for_symbols(["S0"])
    assert calls == 6
    await collector.close()
