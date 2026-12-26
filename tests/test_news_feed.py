"""News prompt-formatter tests."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

from halal_trader.market_hours import MARKET_TZ
from halal_trader.sentiment.events import NewsEvent
from halal_trader.sentiment.feed import format_news_for_prompt

# Tuesday 22 December 2026, 14:00 in New York.
NOW = datetime(2026, 12, 22, 14, 0, tzinfo=MARKET_TZ)


def _ev(title="x", symbols=None, minutes_ago=30.0, source="wire"):
    return NewsEvent(
        title=title,
        source=source,
        url=f"http://example.com/{title}",
        published_at=(NOW - timedelta(minutes=minutes_ago)).astimezone(UTC).isoformat(),
        sentiment="neutral",
        symbols=symbols or [],
    )


def test_format_empty_returns_empty_string():
    assert format_news_for_prompt([], now=NOW) == ""


def test_each_headline_carries_its_source_and_time():
    text = format_news_for_prompt([_ev("Guidance cut", ["AAPL"], source="Reuters")], now=NOW)
    assert text == "  - [AAPL] Guidance cut (Reuters, Tue 22 Dec 13:30 ET)"


def test_one_article_under_four_tickers_is_one_line():
    """On 2026-12-22 one Apple article took four of the six places."""
    apple = "Apple (AAPL): iPhone, Wearables, and Mac Sales Beat Expectations"
    events = [_ev(apple, [s], i) for i, s in enumerate(("MSFT", "JNJ", "AMAT", "AAPL"))]
    text = format_news_for_prompt([*events, _ev("Export bill hits chips", ["NVDA"], 200)], now=NOW)
    assert text.count("iPhone") == 1 and "[MSFT, JNJ, AMAT, AAPL]" in text
    assert "Export bill" in text


def test_a_company_has_at_most_two_lines_under_both_its_share_classes():
    events = [_ev(f"g{i}", ["GOOG" if i % 2 else "GOOGL"], i) for i in range(6)]
    text = format_news_for_prompt([*events, _ev("other", ["LIN"], 300)], now=NOW)
    assert "g0" in text and "g1" in text and "g2" not in text and "other" in text


def test_only_since_the_last_close():
    events = [_ev("fresh", ["AAPL"]), _ev("yesterday noon", ["AAPL"], 26 * 60)]
    text = format_news_for_prompt(events, now=NOW)
    assert "fresh" in text and "yesterday noon" not in text


def test_format_filter_by_symbol():
    events = [_ev("AAPL news", ["AAPL"]), _ev("TSLA rally", ["TSLA"])]
    text = format_news_for_prompt(events, symbol_filter=["AAPL"], now=NOW)
    assert "AAPL news" in text and "TSLA" not in text


def test_format_filter_keeps_unscoped_events():
    """Events without symbols are general-market: keep them."""
    events = [_ev("Macro: Fed cuts rates"), _ev("TSLA rally", ["TSLA"])]
    text = format_news_for_prompt(events, symbol_filter=["AAPL"], now=NOW)
    assert "Macro" in text and "TSLA" not in text


def test_the_newest_are_kept_newest_first():
    events = [_ev(f"e{i:02d}", [f"S{i}"], i) for i in range(20)]
    lines = format_news_for_prompt(events, limit=3, now=NOW).splitlines()
    assert [line.split("] ")[1][:3] for line in lines] == ["e00", "e01", "e02"]


def test_headlines_not_fetched_are_not_shown_as_none():
    text = format_news_for_prompt([], now=NOW, unread=["AAPL", "AMD"])
    assert "not known: AAPL, AMD." in text
