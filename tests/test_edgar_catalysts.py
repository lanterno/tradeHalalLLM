"""Tests for the SEC EDGAR 8-K catalyst source."""

from __future__ import annotations

import asyncio
import time
from collections.abc import Awaitable, Callable
from datetime import UTC, datetime, timedelta

import httpx
import pytest

from halal_trader.market_hours import MARKET_TZ
from halal_trader.trading import edgar_catalysts
from halal_trader.trading.catalysts import StockCatalystFeed
from halal_trader.trading.edgar_catalysts import (
    ITEM_LABELS,
    EDGAREightKSource,
)

# Tuesday 15 December 2026, 09:45 in New York. Oracle had filed its results on
# Monday at 21:15:02 UTC, a quarter of an hour after the close.
NOW = datetime(2026, 12, 15, 9, 45, tzinfo=MARKET_TZ)


@pytest.fixture(autouse=True)
def _that_morning(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(edgar_catalysts, "now_eastern", lambda: NOW)


def _date(days_from_now: float) -> str:
    return (NOW + timedelta(days=days_from_now)).date().isoformat()


def _ticker_map_payload() -> dict:
    return {
        "0": {"cik_str": 320193, "ticker": "AAPL", "title": "Apple Inc"},
        "1": {"cik_str": 789019, "ticker": "MSFT", "title": "Microsoft Corp"},
    }


def _submissions_payload(filings: list[dict]) -> dict:
    """Build an EDGAR-shaped submissions response from a flat filings list."""
    return {
        "filings": {
            "recent": {
                "form": [f["form"] for f in filings],
                "filingDate": [f["filingDate"] for f in filings],
                "primaryDocument": [f.get("primaryDocument", "") for f in filings],
                "accessionNumber": [f.get("accessionNumber", "") for f in filings],
                "items": [f.get("items", "") for f in filings],
                "acceptanceDateTime": [f.get("accepted", "") for f in filings],
            }
        }
    }


def _mock_handler(submissions_by_cik: dict[str, dict]):
    """Return a transport that serves the ticker map + each CIK's submissions."""

    def handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        if "company_tickers.json" in url:
            return httpx.Response(200, json=_ticker_map_payload())
        for cik, payload in submissions_by_cik.items():
            if cik in url:
                return httpx.Response(200, json=payload)
        return httpx.Response(404, json={})

    return handler


def _client_with(submissions_by_cik: dict[str, dict]) -> httpx.AsyncClient:
    return httpx.AsyncClient(
        transport=httpx.MockTransport(_mock_handler(submissions_by_cik)),
        headers={"User-Agent": "Test (test@example.com)"},
    )


# ── Disabled paths ───────────────────────────────────────────────


@pytest.mark.asyncio
async def test_no_user_agent_returns_empty() -> None:
    src = EDGAREightKSource(user_agent="")
    assert await src.fetch(["AAPL"]) == []


@pytest.mark.asyncio
async def test_no_symbols_returns_empty() -> None:
    src = EDGAREightKSource(user_agent="Test (t@e.com)")
    src._client = _client_with({})
    assert await src.fetch([]) == []
    await src.aclose()


# ── Happy path ───────────────────────────────────────────────────


@pytest.mark.asyncio
async def test_fetches_8k_for_known_ticker() -> None:
    submissions = {
        "0000320193": _submissions_payload(
            [
                {
                    "form": "8-K",
                    "filingDate": _date(0),
                    "primaryDocument": "aapl-20260427.htm",
                    "accessionNumber": "0000320193-26-000010",
                    "items": "2.02,9.01",
                },
            ]
        ),
    }
    src = EDGAREightKSource(user_agent="Test (t@e.com)")
    src._client = _client_with(submissions)
    out = await src.fetch(["AAPL"])
    assert len(out) == 1
    c = out[0]
    assert c.symbol == "AAPL"
    assert c.source == "edgar"
    assert c.kind.startswith("8-k:")
    # 2.02 = earnings results
    assert "earnings" in c.title.lower() or "results" in c.title.lower()
    assert c.url.startswith("https://www.sec.gov/Archives/edgar/data/")
    await src.aclose()


@pytest.mark.asyncio
async def test_skips_non_8k_filings() -> None:
    submissions = {
        "0000320193": _submissions_payload(
            [
                {"form": "10-K", "filingDate": _date(0), "items": ""},
                {"form": "8-K", "filingDate": _date(0), "items": "5.02"},
                {"form": "10-Q", "filingDate": _date(0), "items": ""},
            ]
        ),
    }
    src = EDGAREightKSource(user_agent="Test (t@e.com)")
    src._client = _client_with(submissions)
    out = await src.fetch(["AAPL"])
    assert len(out) == 1
    assert "executive" in out[0].title.lower() or "departure" in out[0].title.lower()
    await src.aclose()


RESULTS = {
    "form": "8-K",
    "filingDate": "2026-12-14",
    "accepted": "2026-12-14T21:15:02.000Z",
    "accessionNumber": "0000320193-26-000010",
    "items": "2.02,9.01",
}


def _edgar(filing: dict, header: str | None) -> httpx.AsyncClient:
    submissions = _mock_handler({"0000320193": _submissions_payload([filing])})

    def handler(request: httpx.Request) -> httpx.Response:
        if "/Archives/" in str(request.url):
            return httpx.Response(200, text=header) if header else httpx.Response(404)
        return submissions(request)

    return httpx.AsyncClient(transport=httpx.MockTransport(handler))


@pytest.mark.asyncio
async def test_results_filed_after_the_close_are_there_the_next_morning() -> None:
    """The filing date, read as midnight UTC, was over 24 hours old by the next open."""
    src = EDGAREightKSource(user_agent="Test (t@e.com)")
    src._client = _edgar(RESULTS, "<ACCEPTANCE-DATETIME>20261214161502")
    [c] = await src.fetch(["AAPL"])
    assert c.timestamp == datetime(2026, 12, 14, 21, 15, 2, tzinfo=UTC)
    assert c.title == "8-K: results of operations (earnings)"
    assert "about" not in c.extra
    await src.aclose()


@pytest.mark.asyncio
async def test_a_filing_of_before_the_last_close_is_left_out() -> None:
    src = EDGAREightKSource(user_agent="Test (t@e.com)")
    src._client = _edgar(RESULTS, "<ACCEPTANCE-DATETIME>20261214155959")
    assert await src.fetch(["AAPL"]) == []
    await src.aclose()


@pytest.mark.asyncio
async def test_without_a_header_the_lists_time_stands_and_is_not_called_certain() -> None:
    src = EDGAREightKSource(user_agent="Test (t@e.com)")
    src._client = _edgar(RESULTS, None)
    [c] = await src.fetch(["AAPL"])
    assert c.timestamp == datetime(2026, 12, 14, 21, 15, 2, tzinfo=UTC)
    assert c.extra["about"] == "or up to 5 h earlier"
    await src.aclose()


@pytest.mark.asyncio
async def test_a_listed_time_still_to_come_is_late_by_new_yorks_offset() -> None:
    early = RESULTS | {"filingDate": "2026-12-15", "accepted": "2026-12-15T18:01:00.000Z"}
    src = EDGAREightKSource(user_agent="Test (t@e.com)")
    src._client = _edgar(early, None)
    [c] = await src.fetch(["AAPL"])
    assert c.timestamp == datetime(2026, 12, 15, 8, 1, tzinfo=MARKET_TZ)
    await src.aclose()


@pytest.mark.asyncio
async def test_the_screens_numbers_spare_edgars_ticker_map() -> None:
    async def ciks(symbols: list[str]) -> dict[str, int]:
        return {"AAPL": 320193}

    def handler(request: httpx.Request) -> httpx.Response:
        assert "company_tickers" not in str(request.url)
        return httpx.Response(200, json=_submissions_payload([]))

    src = EDGAREightKSource(user_agent="Test (t@e.com)", ciks=ciks)
    src._client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    assert await src.fetch(["AAPL"]) == [] and src.unread == []
    await src.aclose()


@pytest.mark.asyncio
async def test_unknown_ticker_is_named_as_not_read() -> None:
    src = EDGAREightKSource(user_agent="Test (t@e.com)")
    src._client = _client_with({"0000320193": _submissions_payload([])})
    out = await src.fetch(["AAPL", "UNKNOWN_TICKER"])
    assert out == []
    assert src.unread == ["SEC filings of UNKNOWN_TICKER"]
    await src.aclose()


@pytest.mark.asyncio
async def test_handles_unparseable_filing_date() -> None:
    submissions = {
        "0000320193": _submissions_payload(
            [
                {"form": "8-K", "filingDate": "not-a-date", "items": "2.02"},
                {"form": "8-K", "filingDate": _date(0), "items": "5.02"},
            ]
        ),
    }
    src = EDGAREightKSource(user_agent="Test (t@e.com)")
    src._client = _client_with(submissions)
    out = await src.fetch(["AAPL"])
    assert len(out) == 1
    await src.aclose()


# ── Caching ──────────────────────────────────────────────────────


@pytest.mark.asyncio
async def test_filings_cached_per_symbol() -> None:
    call_count = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal call_count
        url = str(request.url)
        if "company_tickers.json" in url:
            return httpx.Response(200, json=_ticker_map_payload())
        call_count += 1
        return httpx.Response(
            200,
            json=_submissions_payload([{"form": "8-K", "filingDate": _date(0), "items": "8.01"}]),
        )

    src = EDGAREightKSource(user_agent="Test (t@e.com)")
    src._client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    await src.fetch(["AAPL"])
    await src.fetch(["AAPL"])  # second call — cached
    await src.fetch(["AAPL"])
    assert call_count == 1
    await src.aclose()


@pytest.mark.asyncio
async def test_ticker_map_cached() -> None:
    map_calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal map_calls
        url = str(request.url)
        if "company_tickers.json" in url:
            map_calls += 1
            return httpx.Response(200, json=_ticker_map_payload())
        return httpx.Response(
            200,
            json=_submissions_payload([{"form": "8-K", "filingDate": _date(0), "items": "8.01"}]),
        )

    src = EDGAREightKSource(user_agent="Test (t@e.com)")
    src._client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    await src.fetch(["AAPL"])
    await src.fetch(["MSFT"])  # different ticker — but map cached
    assert map_calls == 1
    await src.aclose()


# ── Error handling ───────────────────────────────────────────────


@pytest.mark.asyncio
async def test_ticker_map_failure_returns_empty_and_says_so() -> None:
    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(500)

    src = EDGAREightKSource(user_agent="Test (t@e.com)")
    src._client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    out = await src.fetch(["AAPL"])
    assert out == []
    assert src.unread == ["SEC filings"]
    await src.aclose()


@pytest.mark.asyncio
async def test_per_cik_failure_only_drops_that_ticker() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        if "company_tickers.json" in url:
            return httpx.Response(200, json=_ticker_map_payload())
        if "0000789019" in url:  # MSFT — fail
            return httpx.Response(500)
        # AAPL — succeed
        return httpx.Response(
            200,
            json=_submissions_payload([{"form": "8-K", "filingDate": _date(0), "items": "2.02"}]),
        )

    src = EDGAREightKSource(user_agent="Test (t@e.com)")
    src._client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    out = await src.fetch(["AAPL", "MSFT"])
    symbols = {c.symbol for c in out}
    assert symbols == {"AAPL"}
    assert src.unread == ["SEC filings of MSFT"]
    await src.aclose()


# ── A slow or refusing EDGAR ─────────────────────────────────────

Answer = Callable[[httpx.Request], Awaitable[httpx.Response]]


def _five_results(www: Answer, asked: list[str]) -> EDGAREightKSource:
    """Five names, each with results filed since the close; ``www`` answers for headers."""
    names = {f"N{i}": 1000 + i for i in range(5)}

    async def ciks(symbols: list[str]) -> dict[str, int]:
        return names

    async def handler(request: httpx.Request) -> httpx.Response:
        if request.url.host == "www.sec.gov":
            asked.append(str(request.url))
            return await www(request)
        cik = int(request.url.path.removesuffix(".json")[-10:])
        filing = RESULTS | {"accessionNumber": f"{cik:010d}-26-000001"}
        return httpx.Response(200, json=_submissions_payload([filing]))

    src = EDGAREightKSource(user_agent="Test (t@e.com)", ciks=ciks)
    src._client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    return src


async def _refuses(_request: httpx.Request) -> httpx.Response:
    return httpx.Response(429, headers={"Retry-After": "600"})


async def _blocks(_request: httpx.Request) -> httpx.Response:
    return httpx.Response(403)


async def _hangs(_request: httpx.Request) -> httpx.Response:
    await asyncio.sleep(3600)
    raise AssertionError("unreachable")


@pytest.mark.parametrize("www", [_refuses, _blocks, _hangs])
async def test_without_www_sec_gov_every_filing_is_still_shown_at_once(
    monkeypatch: pytest.MonkeyPatch, www: Answer
) -> None:
    """A look waited 90 s for it, then lost the filings it had already read."""
    monkeypatch.setattr(edgar_catalysts, "_WWW_S", 0.2)
    asked: list[str] = []
    src = _five_results(www, asked)
    names = [f"N{i}" for i in range(5)]
    started = time.monotonic()
    async with asyncio.timeout(10):
        for _ in range(2):  # the next look does not ask again either
            out = await src.fetch(names)
            assert [c.symbol for c in out] == names and src.unread == []
            assert {c.extra["about"] for c in out} == {"or up to 5 h earlier"}
    assert time.monotonic() - started < 5
    assert len(asked) == 1
    await src.aclose()


async def test_www_sec_gov_is_asked_again_after_its_rest(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(edgar_catalysts, "_WWW_REST_S", 0)
    asked: list[str] = []
    src = _five_results(_refuses, asked)
    await src.fetch(["N0"])
    await src.fetch(["N0"])
    assert len(asked) == 2
    await src.aclose()


async def test_when_the_time_runs_out_what_was_read_is_kept(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(edgar_catalysts, "_FETCH_S", 1.0)

    async def ciks(symbols: list[str]) -> dict[str, int]:
        return {"AAPL": 320193, "MSFT": 789019, "AMD": 2488}

    async def handler(request: httpx.Request) -> httpx.Response:
        if request.url.host == "www.sec.gov":
            return httpx.Response(200, text="<ACCEPTANCE-DATETIME>20261214161502")
        if "0000320193" not in request.url.path:
            await asyncio.sleep(3600)
        return httpx.Response(200, json=_submissions_payload([RESULTS]))

    src = EDGAREightKSource(user_agent="Test (t@e.com)", ciks=ciks)
    src._client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    feed = StockCatalystFeed(sources=[src])
    async with asyncio.timeout(10):
        [c] = await feed.fetch_all(["AAPL", "MSFT", "AMD"])
    assert c.symbol == "AAPL"
    assert feed.unread == ["SEC filings of MSFT, AMD"]
    await src.aclose()


async def test_one_name_without_a_number_does_not_cost_the_others() -> None:
    """The ticker map failing, for one name the screen lacks, emptied the whole block."""

    async def ciks(symbols: list[str]) -> dict[str, int]:
        return {"AAPL": 320193}

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.host == "www.sec.gov":
            return httpx.Response(503)
        return httpx.Response(200, json=_submissions_payload([RESULTS]))

    src = EDGAREightKSource(user_agent="Test (t@e.com)", ciks=ciks)
    src._client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    [c] = await src.fetch(["AAPL", "NEWCO"])
    assert c.symbol == "AAPL" and src.unread == ["SEC filings of NEWCO"]
    await src.aclose()


# ── Feed integration ─────────────────────────────────────────────


@pytest.mark.asyncio
async def test_integrates_with_StockCatalystFeed() -> None:
    submissions = {
        "0000320193": _submissions_payload(
            [{"form": "8-K", "filingDate": _date(0), "items": "5.02"}]
        ),
    }
    src = EDGAREightKSource(user_agent="Test (t@e.com)")
    src._client = _client_with(submissions)
    feed = StockCatalystFeed(sources=[src])
    out = await feed.fetch_all(["AAPL"])
    assert len(out) >= 1
    assert out[0].source == "edgar"
    await src.aclose()


# ── Smoke ────────────────────────────────────────────────────────


def test_item_labels_cover_high_impact() -> None:
    for high_impact in ("2.02", "5.02", "1.01", "2.05"):
        assert high_impact in ITEM_LABELS
