"""One stock's page: its chart, its quote and risk, its halal margins, its numbers."""

from __future__ import annotations

import json
import math
from datetime import UTC, date, datetime, timedelta

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncEngine

from halal_trader.data.alpaca_market import DailyBar
from halal_trader.market_hours import MARKET_TZ
from halal_trader.portfolio import stock_numbers, stock_page
from halal_trader.web import app as web_app

FRIDAY = date(2026, 12, 18)
SATURDAY_NOON = datetime(2026, 12, 19, 12, 0, tzinfo=MARKET_TZ)


def _bars(symbol: str, closes: list[float], *, last: date = FRIDAY) -> list[DailyBar]:
    """One bar a weekday, ending on ``last``."""
    days: list[date] = []
    d = last
    while len(days) < len(closes):
        if d.weekday() < 5:
            days.append(d)
        d -= timedelta(days=1)
    days.reverse()
    return [
        DailyBar(symbol, day, c, c * 1.01, c * 0.99, c, 1_000.0, None, None)
        for day, c in zip(days, closes, strict=True)
    ]


class FakeMarket:
    def __init__(self, bars: list[DailyBar], minutes: list[dict] | None = None) -> None:
        self.bars = bars
        self.minutes = minutes or []
        self.calls: list[dict] = []

    async def daily_bars(self, symbols, *, start, adjustment, timeframe="1Day"):
        self.calls.append(
            {"symbols": sorted(symbols), "adjustment": adjustment, "frame": timeframe}
        )
        return [b for b in self.bars if b.symbol in symbols and b.day >= start]

    async def minute_bars_many(self, symbols, *, start, end, timeframe):
        self.calls.append({"start": start, "end": end, "frame": timeframe})
        return dict.fromkeys(symbols, self.minutes)

    async def aclose(self) -> None:
        pass


def _minute(hour: int, minute: int, close: float, day: date = FRIDAY) -> dict:
    t = datetime(day.year, day.month, day.day, hour, minute, tzinfo=MARKET_TZ).astimezone(UTC)
    return {"t": t.isoformat().replace("+00:00", "Z"), "c": close}


# ── the chart ─────────────────────────────────────────────────────────


async def test_a_day_shows_the_regular_session_against_the_close_before() -> None:
    market = FakeMarket(
        _bars("MU", [100.0, 104.0]),
        minutes=[
            _minute(8, 0, 101.0),
            _minute(9, 30, 102.0),
            _minute(15, 55, 104.0),
            _minute(16, 5, 99.0),
        ],
    )

    got = await stock_page.history(market, "MU", "1D", now=SATURDAY_NOON)

    assert [p["c"] for p in got["points"]] == [102.0, 104.0]  # no pre- or after-market
    assert got["points"][0]["t"] == "2026-12-18T14:30:00Z"
    assert got["base"] == 100.0 and got["sessions"] == ["2026-12-18"]
    assert got["frame"] == "5Min" and got["complete"] is True and got["delay_minutes"] == 16
    assert market.calls[0]["adjustment"] == "split"


async def test_a_week_spans_five_sessions_in_quarter_hours() -> None:
    market = FakeMarket(_bars("MU", [float(i) for i in range(1, 8)]))

    got = await stock_page.history(market, "MU", "1W", now=SATURDAY_NOON)

    assert got["sessions"] == ["2026-12-14", "2026-12-15", "2026-12-16", "2026-12-17", "2026-12-18"]
    assert got["base"] == 2.0 and market.calls[1]["frame"] == "15Min"


async def test_five_years_are_weekly_bars_measured_from_the_first() -> None:
    market = FakeMarket(_bars("MU", [10.0, 12.0, 15.0]))

    got = await stock_page.history(market, "MU", "5Y", now=SATURDAY_NOON)

    assert market.calls == [{"symbols": ["MU"], "adjustment": "split", "frame": "1Week"}]
    assert got["base"] == 10.0 and got["points"][-1] == {"t": "2026-12-18", "c": 15.0}


async def test_a_symbol_with_no_bars_has_an_empty_chart() -> None:
    got = await stock_page.history(FakeMarket([]), "NONE", "1D", now=SATURDAY_NOON)
    assert got["points"] == [] and got["base"] is None


# ── the quote and the risk ────────────────────────────────────────────


def test_the_quote_reads_the_change_the_years_range_and_the_volume_against_usual() -> None:
    bars = _bars("MU", [50.0] * 20 + [40.0, 60.0])
    bars[-1] = DailyBar("MU", FRIDAY, 60.0, 61.0, 59.0, 60.0, 3_000.0, None, None)

    q = stock_page.quote(bars, now=SATURDAY_NOON)

    assert q is not None
    assert q["change"] == pytest.approx(0.5) and q["close"] == 60.0
    assert q["low_52w"] == pytest.approx(39.6) and q["high_52w"] == 61.0
    assert q["volume"] == 3_000.0 and q["usual_volume"] == 1_000.0


def test_risk_reads_the_swing_the_worst_fall_and_the_beta() -> None:
    # The benchmark wobbles; the stock moves twice as much each day.
    bench_returns = [0.01 if i % 2 else -0.008 for i in range(200)]
    bench, mine = [100.0], [100.0]
    for r in bench_returns:
        bench.append(bench[-1] * math.exp(r))
        mine.append(mine[-1] * math.exp(2 * r))

    got = stock_page.risk(_bars("MU", mine), _bars("SPUS", bench))

    assert got is not None
    assert got["beta"] == pytest.approx(2.0)
    assert got["max_drawdown"] == pytest.approx(math.exp(-0.016) - 1)
    assert got["return"] == pytest.approx(mine[-1] / mine[0] - 1)
    assert got["benchmark"] == "SPUS" and got["volatility"] > 0


def test_too_short_a_history_has_no_risk_figures() -> None:
    assert stock_page.risk(_bars("NEW", [10.0] * 30), _bars("SPUS", [10.0] * 30)) is None


# ── the page ──────────────────────────────────────────────────────────

AS_OF = date(2026, 12, 17)
METRICS = {
    "price": 50.0,
    "shares_outstanding": 10.0,
    "interest_bearing_debt": 20.0,
    "debt_ratio": 0.12,
    "cash_ratio": 0.2,
    "receivables_ratio": 0.1,
}


async def _seed(engine: AsyncEngine) -> None:
    async with engine.begin() as conn:
        await conn.execute(
            text(
                "INSERT INTO halal_screen_results (as_of, symbol, cik, sic_description, verdict, "
                "reasons, metrics, method, screened_at) VALUES (:d, 'MU', 723125, "
                "'Semiconductors & Related Devices', 'halal', '[]', CAST(:m AS JSONB), 'test', "
                "now())"
            ),
            {"d": AS_OF, "m": json.dumps(METRICS)},
        )
        await conn.execute(
            text(
                "INSERT INTO market_assets (symbol, name, exchange, tradable, fractionable, "
                "status, synced_at) VALUES ('MU', 'Micron Technology, Inc. Common Stock', "
                "'NASDAQ', true, true, 'active', now())"
            )
        )


class FakeSec:
    def __init__(self, fail: bool = False) -> None:
        self.fail = fail
        self.asked = 0

    async def company_facts(self, cik: int) -> dict:
        self.asked += 1
        if self.fail:
            raise RuntimeError("EDGAR is down")
        return {
            "us-gaap": {
                "NetIncomeLoss": {
                    "units": {
                        "USD": [
                            {
                                "start": "2025-09-01",
                                "end": "2026-08-31",
                                "val": 25.0,
                                "filed": "2026-10-01",
                            }
                        ]
                    }
                }
            }
        }


async def test_the_page_reads_the_numbers_once_and_keeps_them(engine: AsyncEngine) -> None:
    await _seed(engine)
    market = FakeMarket(_bars("MU", [40.0, 50.0]) + _bars("SPUS", [10.0, 10.0]))
    sec = FakeSec()

    page = await stock_page.page(engine, market, "MU", sec=sec, now=SATURDAY_NOON)

    assert page is not None
    assert page["name"] == "Micron Technology, Inc." and page["sector"]
    assert page["quote"]["change"] == pytest.approx(0.25)
    assert page["risk"] is None  # two sessions say nothing about risk
    halal = page["halal"]
    assert halal["verdict"] == "halal" and halal["purify_share"] == 0.05  # unknown: the most
    assert halal["grade"] is None  # interest income unmeasured: no grade
    assert [r["limit"] for r in halal["ratios"]] == [0.30, 0.30, 0.49, 0.05]
    pe = page["numbers"]["groups"][0]["items"][0]
    assert pe["key"] == "pe" and pe["value"] == pytest.approx(20.0)  # 50 x 10 / 25
    assert page["deep_dive"] is None and page["note"] is None
    assert page["record"]["readings"] == 0 and page["record"]["this_stock"] == []
    assert market.calls[0]["symbols"] == ["MU", "SPUS"]

    # A week has not passed: the SEC is not asked again, even when it is down.
    again = await stock_page.page(engine, market, "MU", sec=FakeSec(fail=True), now=SATURDAY_NOON)
    assert again is not None and again["numbers"]["groups"][0]["items"][0][
        "value"
    ] == pytest.approx(20.0)
    assert sec.asked == 1


async def test_numbers_stay_when_the_sec_fails_on_a_stale_row(engine: AsyncEngine) -> None:
    await _seed(engine)
    await stock_numbers.store(engine, "MU", 723125, {"net_income": 50.0})
    later = SATURDAY_NOON + timedelta(days=30)
    market = FakeMarket(_bars("MU", [50.0, 50.0], last=date(2027, 1, 15)))

    page = await stock_page.page(engine, market, "MU", sec=FakeSec(fail=True), now=later)

    assert page is not None and page["numbers"]["groups"][0]["items"][0]["value"] == pytest.approx(
        10.0
    )


async def test_a_symbol_outside_the_screen_has_no_page(engine: AsyncEngine) -> None:
    await _seed(engine)
    assert await stock_page.page(engine, FakeMarket([]), "ZZZ", sec=None, now=SATURDAY_NOON) is None


def test_only_ticker_shapes_are_symbols() -> None:
    assert stock_page.valid_symbol("BRK.B") and stock_page.valid_symbol("MU")
    assert not stock_page.valid_symbol("mu") and not stock_page.valid_symbol("A;B")
    assert not stock_page.valid_symbol("ABCDEFGHIJK")


# ── the endpoints ─────────────────────────────────────────────────────


@pytest.fixture
def client(database_url, tmp_path, monkeypatch):
    monkeypatch.setenv("LOG_DIR", str(tmp_path / "logs"))
    from halal_trader import config

    monkeypatch.setattr(config, "_settings", None)
    with TestClient(web_app.create_app()) as c:
        yield c
    config._settings = None


def test_an_unknown_range_or_symbol_is_not_found(client) -> None:
    assert client.get("/api/market/history/MU?range=2D").status_code == 404
    assert client.get("/api/market/history/A%3BB").status_code == 404
    assert client.get("/api/market/stock/A%3BB").status_code == 404


def test_the_chart_says_so_when_alpaca_cannot_be_read(client, monkeypatch) -> None:
    async def down(*args, **kwargs):
        raise RuntimeError("Alpaca is down")

    monkeypatch.setattr(stock_page, "history", down)
    body = client.get("/api/market/history/MU?range=1D").json()
    assert body == {"unavailable": "Alpaca's bars could not be read"}


def test_a_stock_outside_the_screen_is_not_found(client, monkeypatch) -> None:
    from halal_trader.data.alpaca_market import AlpacaMarketData

    monkeypatch.setattr(
        AlpacaMarketData, "from_settings", classmethod(lambda cls, s: FakeMarket([]))
    )
    response = client.get("/api/market/stock/ZZZ")
    assert response.status_code == 404


def test_a_page_carries_its_reading_and_what_is_happening_to_it(client, monkeypatch) -> None:
    from halal_trader.data.alpaca_market import AlpacaMarketData
    from halal_trader.portfolio import stock_reading

    monkeypatch.setattr(
        AlpacaMarketData, "from_settings", classmethod(lambda cls, s: FakeMarket([]))
    )

    async def opened(engine, market, symbol, *, sec, now):
        return {
            "symbol": symbol,
            "name": "Micron",
            "deep_dive": None,
            "numbers": None,
            "quote": None,
            "halal": {"screen": "2026-12-26"},
        }

    monkeypatch.setattr(stock_page, "page", opened)
    monkeypatch.setattr(stock_reading, "web_sessions", lambda engine, settings: None)
    body = client.get("/api/market/stock/MU").json()
    assert body["name"] == "Micron"
    assert body["deep_dive"] is None and body["deep_dive_status"] == "off"
