"""Tests for the FRED release-calendar catalyst source."""

from __future__ import annotations

from datetime import date, datetime, timedelta

import httpx
import pytest

from halal_trader.market_hours import MARKET_TZ, today_eastern
from halal_trader.trading import fred_catalysts
from halal_trader.trading.catalysts import StockCatalystFeed
from halal_trader.trading.fred_catalysts import (
    FOMC_DECISIONS,
    FRED_RELEASE_IDS,
    FREDReleaseCalendarSource,
)


def _mock_transport(payload_by_id: dict[int, dict]) -> httpx.MockTransport:
    """Mock transport that returns scripted JSON keyed on release_id."""

    def handler(request: httpx.Request) -> httpx.Response:
        rid = int(request.url.params["release_id"])
        body = payload_by_id.get(rid, {"release_dates": []})
        return httpx.Response(200, json=body)

    return httpx.MockTransport(handler)


def _mock_source(
    payload_by_id: dict[int, dict],
    *,
    api_key: str = "test-key",
    enabled: tuple[str, ...] = ("cpi", "fomc"),
    look_ahead_days: int = 30,
) -> FREDReleaseCalendarSource:
    src = FREDReleaseCalendarSource(
        api_key=api_key,
        enabled_releases=enabled,
        look_ahead_days=look_ahead_days,
    )
    src._client = httpx.AsyncClient(transport=_mock_transport(payload_by_id))
    return src


def _date(days_from_now: int) -> str:
    return (today_eastern() + timedelta(days=days_from_now)).isoformat()


# ── Empty / disabled paths ───────────────────────────────────────


@pytest.mark.asyncio
async def test_no_api_key_returns_empty() -> None:
    src = FREDReleaseCalendarSource(api_key="")
    out = await src.fetch(["AAPL"])
    assert out == []


@pytest.mark.asyncio
async def test_no_symbols_returns_empty() -> None:
    src = _mock_source({10: {"release_dates": [{"date": _date(7)}]}})
    out = await src.fetch([])
    assert out == []
    await src.aclose()


# ── Release-date parsing ─────────────────────────────────────────


@pytest.mark.asyncio
async def test_fetches_and_emits_per_symbol_catalyst() -> None:
    src = _mock_source(
        {
            FRED_RELEASE_IDS["cpi"]: {"release_dates": [{"date": _date(5)}]},
            FRED_RELEASE_IDS["gdp"]: {"release_dates": [{"date": _date(14)}]},
        },
        enabled=("cpi", "gdp"),
    )
    out = await src.fetch(["AAPL", "MSFT"])
    # 2 releases × 2 symbols = 4 catalysts
    assert len(out) == 4
    kinds = {c.kind for c in out}
    assert kinds == {"cpi", "gdp"}
    symbols = {c.symbol for c in out}
    assert symbols == {"AAPL", "MSFT"}
    assert all(c.source == "fred" for c in out)
    await src.aclose()


@pytest.mark.asyncio
async def test_skips_past_dates() -> None:
    cpi_id = FRED_RELEASE_IDS["cpi"]
    src = _mock_source(
        {
            cpi_id: {
                "release_dates": [
                    {"date": _date(-5)},  # past — drop
                    {"date": _date(7)},  # future — keep
                ]
            }
        },
        enabled=("cpi",),
    )
    out = await src.fetch(["AAPL"])
    assert len(out) == 1
    assert out[0].timestamp.date() > today_eastern()
    await src.aclose()


@pytest.mark.asyncio
async def test_skips_unparseable_dates() -> None:
    cpi_id = FRED_RELEASE_IDS["cpi"]
    src = _mock_source(
        {
            cpi_id: {
                "release_dates": [
                    {"date": "not-a-date"},
                    {"date": _date(3)},
                ]
            }
        },
        enabled=("cpi",),
    )
    out = await src.fetch(["AAPL"])
    assert len(out) == 1
    await src.aclose()


@pytest.mark.asyncio
async def test_unknown_release_skipped() -> None:
    src = _mock_source({}, enabled=("cpi", "made_up_release"))  # type: ignore[arg-type]
    out = await src.fetch(["AAPL"])
    # Only 'cpi' is mapped, but we returned no dates for it -> empty
    assert out == []
    await src.aclose()


@pytest.mark.asyncio
async def test_a_monthly_release_without_a_next_date_is_named_as_not_known() -> None:
    """January's CPI was missing from FRED's calendar, and the prompt said nothing of it."""
    dates = {"release_dates": [{"date": _date(-9)}]}
    src = _mock_source({FRED_RELEASE_IDS["cpi"]: dates}, enabled=("cpi",))
    assert await src.fetch(["AAPL"]) == []
    assert src.unread == ["the next date of the CPI (consumer prices)"]
    await src.aclose()


@pytest.mark.asyncio
async def test_a_next_date_beyond_the_days_shown_is_known_and_not_shown() -> None:
    asked: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        asked.append(request.url.params["realtime_end"])
        return httpx.Response(200, json={"release_dates": [{"date": _date(34)}]})

    src = FREDReleaseCalendarSource(api_key="key", enabled_releases=("cpi",))
    src._client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    assert await src.fetch(["AAPL"]) == [] and src.unread == []
    assert asked == [_date(45)]
    await src.aclose()


# ── HTTP error handling ──────────────────────────────────────────


@pytest.mark.asyncio
async def test_http_error_degrades_to_empty() -> None:
    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(401, json={"error": "bad key"})

    src = FREDReleaseCalendarSource(api_key="bad-key", enabled_releases=("cpi",))
    src._client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    out = await src.fetch(["AAPL"])
    assert out == []
    await src.aclose()


@pytest.mark.asyncio
async def test_transport_exception_degrades_to_empty() -> None:
    def handler(_request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("boom")

    src = FREDReleaseCalendarSource(api_key="key", enabled_releases=("cpi",))
    src._client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    out = await src.fetch(["AAPL"])
    assert out == []
    await src.aclose()


# ── Caching ──────────────────────────────────────────────────────


@pytest.mark.asyncio
async def test_cache_avoids_repeat_calls() -> None:
    call_count = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal call_count
        call_count += 1
        return httpx.Response(200, json={"release_dates": [{"date": _date(7)}]})

    src = FREDReleaseCalendarSource(api_key="key", enabled_releases=("cpi",))
    src._client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    await src.fetch(["AAPL"])
    await src.fetch(["MSFT"])  # second call — should hit cache
    await src.fetch(["GOOG"])  # third — still cached
    assert call_count == 1
    await src.aclose()


# ── Feed integration ─────────────────────────────────────────────


@pytest.mark.asyncio
async def test_integrates_with_StockCatalystFeed() -> None:
    src = _mock_source(
        {
            FRED_RELEASE_IDS["cpi"]: {"release_dates": [{"date": _date(2)}]},
            FRED_RELEASE_IDS["gdp"]: {"release_dates": [{"date": _date(8)}]},
        },
        enabled=("cpi", "gdp"),
    )
    feed = StockCatalystFeed(sources=[src])
    out = await feed.fetch_all(["AAPL"])
    kinds = {c.kind for c in out}
    assert "cpi" in kinds
    assert "gdp" in kinds
    await src.aclose()


# ── Days, hours and the Fed's meetings ───────────────────────────


def _at(monkeypatch: pytest.MonkeyPatch, day: date) -> None:
    monkeypatch.setattr(fred_catalysts, "today_eastern", lambda: day)


@pytest.mark.asyncio
async def test_a_release_is_kept_on_its_own_day_at_its_hour(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Midnight UTC of the day itself was already past, so it left the list that day."""
    _at(monkeypatch, date(2026, 12, 23))
    gdp = FRED_RELEASE_IDS["gdp"]
    src = _mock_source({gdp: {"release_dates": [{"date": "2026-12-23"}]}}, enabled=("gdp",))
    [c] = await src.fetch(["AAPL"])
    assert c.timestamp == datetime(2026, 12, 23, 8, 30, tzinfo=MARKET_TZ)
    await src.aclose()


@pytest.mark.asyncio
async def test_a_meeting_without_projections_is_on_the_calendar(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """FRED's release 326 comes with four of the eight; January's was never listed."""
    _at(monkeypatch, date(2027, 1, 11))
    src = _mock_source({}, enabled=("fomc",))
    [c] = await src.fetch(["AAPL"])
    assert c.kind == "fomc" and c.timestamp == datetime(2027, 1, 27, 14, tzinfo=MARKET_TZ)
    assert src.unread == []


@pytest.mark.asyncio
async def test_the_end_of_the_list_of_meetings_is_said(monkeypatch: pytest.MonkeyPatch) -> None:
    _at(monkeypatch, FOMC_DECISIONS[-1])
    src = _mock_source({}, enabled=("fomc",))
    await src.fetch(["AAPL"])
    assert "the Fed's meetings after" in src.unread[0]


def test_there_are_eight_meetings_a_year_on_weekdays() -> None:
    years = [d.year for d in FOMC_DECISIONS]
    assert all(years.count(y) == 8 for y in set(years))
    assert all(d.weekday() < 5 for d in FOMC_DECISIONS)


@pytest.mark.asyncio
async def test_a_release_not_answered_for_is_named_and_asked_for_again() -> None:
    """A refusal used to be kept for six hours as "no dates"."""
    known = httpx.Response(200, json={"release_dates": [{"date": _date(7)}]})
    answers = [httpx.Response(500), known]
    src = FREDReleaseCalendarSource(api_key="key", enabled_releases=("cpi",))
    src._client = httpx.AsyncClient(transport=httpx.MockTransport(lambda _: answers.pop(0)))
    await src.fetch(["AAPL"])
    assert src.unread == ["the dates of the CPI (consumer prices)"]
    await src.fetch(["AAPL"])
    assert src.unread == [] and answers == []
    await src.aclose()
