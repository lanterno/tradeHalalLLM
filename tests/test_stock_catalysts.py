"""Stock catalyst feed tests — multi-source aggregation + prompt formatting."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from unittest.mock import AsyncMock, MagicMock

import pytest

from halal_trader.market_hours import MARKET_TZ
from halal_trader.trading.catalysts import (
    Catalyst,
    StockCatalystFeed,
    format_catalysts_for_prompt,
)

# Wednesday 23 December 2026, 10:45 in New York; GDP came out that day at 08:30.
NOW = datetime(2026, 12, 23, 10, 45, tzinfo=MARKET_TZ)


def _cat(symbol="AAPL", kind="8-k:8.01", **kw):
    base = dict(symbol=symbol, kind=kind, title="x", timestamp=datetime.now(UTC), source="src")
    base.update(kw)
    return Catalyst(**base)


def _filed(symbol: str, at: datetime, title: str = "8-K: results", accession: str = ""):
    return _cat(symbol, title=title, timestamp=at, extra={"accession": accession})


def _gdp(symbol: str, day: int = 23):
    at = datetime(2026, 12, day, 8, 30, tzinfo=MARKET_TZ)
    return _cat(symbol, kind="gdp", title="GDP", timestamp=at)


# ── format_catalysts_for_prompt ────────────────────────────────


def test_a_release_is_one_dated_line_however_many_names_are_asked_about():
    """It came once per name, undated, and its twenty copies filled all eight lines."""
    filed = datetime(2026, 12, 22, 16, 15, tzinfo=MARKET_TZ)
    names = [f"S{i}" for i in range(20)]
    text = format_catalysts_for_prompt([*map(_gdp, names), _filed("S3", filed)], now=NOW)
    assert text.count("GDP") == 1
    assert "GDP: Wed 23 Dec 08:30 ET (today, already out)" in text
    assert "[S3] 8-K: results (Tue 22 Dec 16:15 ET)" in text


@pytest.mark.parametrize(
    ("now", "said"),
    [
        (NOW - timedelta(days=1), "(tomorrow)"),
        (NOW.replace(hour=8, minute=0), "(today, still to come)"),
        (NOW.replace(hour=15, minute=45), "(today, already out)"),
        (NOW + timedelta(days=1), None),
        (NOW - timedelta(days=8), None),  # nothing to somebody trading today
    ],
)
def test_a_release_stays_through_its_own_day(now: datetime, said: str | None):
    text = format_catalysts_for_prompt([_gdp("AAPL")], now=now)
    assert ("GDP" in text) is (said is not None)
    if said:
        assert said in text


def test_filings_run_from_the_last_close_newest_first():
    close = datetime(2026, 12, 22, 16, 0, tzinfo=MARKET_TZ)
    text = format_catalysts_for_prompt(
        [
            _filed("OLD", close - timedelta(minutes=1)),
            _filed("AAPL", close + timedelta(minutes=5), accession="1"),
            _filed("MSFT", NOW - timedelta(minutes=5), accession="2"),
        ],
        now=NOW,
    )
    assert "OLD" not in text
    assert text.index("[MSFT]") < text.index("[AAPL]")


def test_a_weekend_reaches_back_to_fridays_close():
    monday = datetime(2026, 12, 21, 9, 45, tzinfo=MARKET_TZ)
    friday = datetime(2026, 12, 18, 16, 20, tzinfo=MARKET_TZ)
    assert "[AAPL]" in format_catalysts_for_prompt([_filed("AAPL", friday)], now=monday)


def test_one_filing_of_two_share_classes_is_one_line():
    at = NOW - timedelta(hours=1)
    text = format_catalysts_for_prompt(
        [_filed("GOOG", at, accession="1"), _filed("GOOGL", at, accession="1")], now=NOW
    )
    assert "[GOOG, GOOGL]" in text and text.count("8-K: results") == 1


def test_nothing_filed_and_nothing_read_are_not_the_same_words():
    assert "none since the close of Tue 22 Dec" in format_catalysts_for_prompt([], now=NOW)
    text = format_catalysts_for_prompt([], now=NOW, unread=["SEC filings"])
    assert "none since" not in text
    assert "not known: SEC filings." in text


def test_a_time_that_is_not_certain_says_so():
    c = _cat(timestamp=NOW, extra={"accession": "1", "about": "or up to 5 h earlier"})
    assert "10:45 ET, or up to 5 h earlier)" in format_catalysts_for_prompt([c], now=NOW)


def test_format_filters_by_symbol_set():
    at = NOW - timedelta(hours=1)
    text = format_catalysts_for_prompt(
        [_filed("AAPL", at), _filed("MSFT", at)], symbols=["AAPL"], now=NOW
    )
    assert "[AAPL]" in text and "MSFT" not in text


def test_format_respects_limit_and_counts_the_rest():
    cats = [_filed(f"S{i}", NOW - timedelta(minutes=i)) for i in range(20)]
    text = format_catalysts_for_prompt(cats, limit=3, now=NOW)
    assert text.count("8-K: results") == 3 and "and 17 older ones" in text


# ── StockCatalystFeed aggregation ─────────────────────────────


async def test_feed_no_sources_returns_empty():
    feed = StockCatalystFeed()
    assert await feed.fetch_all(["AAPL"]) == []


async def test_feed_no_symbols_returns_empty():
    src = MagicMock()
    src.fetch = AsyncMock(return_value=[_cat()])
    feed = StockCatalystFeed([src])
    assert await feed.fetch_all([]) == []
    src.fetch.assert_not_called()


async def test_feed_combines_multiple_sources_sorted_newest_first():
    older = _cat(title="older", timestamp=datetime.now(UTC) - timedelta(hours=2))
    newer = _cat(title="newer", timestamp=datetime.now(UTC))

    s1 = MagicMock()
    s1.fetch = AsyncMock(return_value=[older])
    s2 = MagicMock()
    s2.fetch = AsyncMock(return_value=[newer])

    feed = StockCatalystFeed([s1, s2])
    result = await feed.fetch_all(["AAPL"])
    assert [c.title for c in result] == ["newer", "older"]


async def test_feed_swallows_per_source_exceptions():
    bad = MagicMock()
    bad.fetch = AsyncMock(side_effect=RuntimeError("api down"))
    good = MagicMock()
    good.fetch = AsyncMock(return_value=[_cat(title="ok")])

    feed = StockCatalystFeed([bad, good])
    result = await feed.fetch_all(["AAPL"])
    assert [c.title for c in result] == ["ok"]
    assert len(feed.unread) == 1  # and the prompt is told that one is missing
