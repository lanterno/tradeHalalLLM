"""Every name's closes in one answer: what a list of shares is worked out from, elsewhere."""

from __future__ import annotations

import json
from datetime import date, timedelta
from typing import Any

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncEngine

from halal_trader.data.alpaca_market import AlpacaMarketData, Split
from halal_trader.find import closes
from halal_trader.find.table import NoTable
from halal_trader.web import app as web_app

MONDAY = date(2026, 12, 21)
FRIDAY = date(2026, 12, 18)


class Notices:
    def __init__(self, *found: Split, broken: bool = False) -> None:
        self.found, self.broken, self.asked = found, broken, []

    async def splits(self, symbols: Any, *, start: date, end: date) -> list[Split]:
        self.asked.append(list(symbols))
        if self.broken:
            raise RuntimeError("no answer")
        return [s for s in self.found if s.symbol in symbols]


async def _put(engine: AsyncEngine, symbol: str, day: date, raw: float, all_: float) -> None:
    async with engine.begin() as conn:
        for adjustment, close in (("raw", raw), ("all", all_)):
            await conn.execute(
                text(
                    "INSERT INTO daily_bars (symbol, day, adjustment, open, high, low, close, "
                    "volume, fetched_at) VALUES (:s, :d, :a, :c, :c, :c, :c, 1, now())"
                ),
                {"s": symbol, "d": day, "a": adjustment, "c": close},
            )


async def _screen(engine: AsyncEngine, **verdicts: str) -> None:
    async with engine.begin() as conn:
        for symbol, verdict in verdicts.items():
            await conn.execute(
                text(
                    "INSERT INTO halal_screen_results (as_of, symbol, sic_description, verdict, "
                    "reasons, metrics, method, screened_at) VALUES (:d, :s, 'Semiconductors', "
                    ":v, '[]', CAST(:m AS JSONB), 'test', now())"
                ),
                {"d": FRIDAY, "s": symbol, "v": verdict, "m": json.dumps({})},
            )


async def test_every_name_is_there_halal_or_not(engine: AsyncEngine) -> None:
    await _screen(engine, YES="halal", NOT="not_halal", DARK="doubtful")
    before = FRIDAY - timedelta(days=1)
    for symbol in ("YES", "NOT"):
        await _put(engine, symbol, before, 390.0, 97.0)
        await _put(engine, symbol, FRIDAY, 400.0, 100.0)
    await _put(engine, "YES", MONDAY, 110.0, 110.0)
    market = Notices(Split("YES", MONDAY, 4.0))
    got = await closes.build(engine, market, today=MONDAY)
    assert (got["screen"], got["session"]) == ("2026-12-18", "2026-12-21")
    assert got["weeks"] == ["2026-12-18", "2026-12-21"]
    assert got["stocks"] == [
        {"symbol": "NOT", "close": 400.0, "day": "2026-12-18", "weekly": [100.0, None]},
        {"symbol": "YES", "close": 110.0, "weekly": [100.0, 110.0]},
    ]
    assert got["splits"] == [{"symbol": "YES", "day": "2026-12-21", "ratio": 4.0}]
    assert market.asked == [["DARK", "NOT", "YES"]]  # everyone, whoever asks


async def test_splits_that_could_not_be_read_are_not_none(engine: AsyncEngine) -> None:
    await _screen(engine, AAA="halal")
    await _put(engine, "AAA", MONDAY, 10.0, 10.0)
    assert (await closes.build(engine, Notices(broken=True), today=MONDAY))["splits"] is None
    assert (await closes.build(engine, Notices(), today=MONDAY))["splits"] == []


async def test_no_screen_or_no_closes_is_said(engine: AsyncEngine) -> None:
    with pytest.raises(NoTable):
        await closes.build(engine, Notices(), today=MONDAY)
    await _screen(engine, AAA="halal")
    with pytest.raises(NoTable):
        await closes.build(engine, Notices(), today=MONDAY)


async def test_the_results_notice_of_a_year_ago_is_found(engine: AsyncEngine) -> None:
    await _screen(engine, AAA="halal")
    await _put(engine, "AAA", MONDAY, 10.0, 10.0)
    async with engine.begin() as conn:
        for ref, at, item in (
            ("a", "2026-01-28T22:00:00Z", "2.02"),
            ("b", "2026-01-05T22:00:00Z", "8.01"),
        ):
            await conn.execute(
                text(
                    "INSERT INTO events (kind, symbol, source, source_id, published_at, "
                    "seen_at, payload) VALUES ('8-k', 'AAA', 'edgar', :r, "
                    "CAST(CAST(:t AS TEXT) AS TIMESTAMPTZ), now(), CAST(:p AS JSONB))"
                ),
                {"r": ref, "t": at, "p": json.dumps({"items": [item]})},
            )
    got = await closes.build(engine, Notices(), today=MONDAY)
    assert got["stocks"][0]["results"] == "2027-01-27"


def test_around_the_next_results() -> None:
    today = date(2026, 12, 21)
    quarters = [date(2026, 1, 28), date(2026, 4, 29), date(2026, 7, 29), date(2026, 10, 28)]
    assert closes.next_results(quarters, today) == date(2027, 1, 27)
    # a first word some weeks before the results is not the results
    for early in (date(2026, 1, 18), date(2026, 1, 2)):
        assert closes.next_results([early, *quarters], today) == date(2027, 1, 27)
    assert closes.next_results([], today) is None
    # it reported two days before the guess: the next is the spring's
    spoke = [*quarters, date(2027, 1, 25)]
    assert closes.next_results(spoke, date(2027, 1, 26)) == date(2027, 4, 28)


def test_the_route(client_with_screen: TestClient) -> None:
    got = client_with_screen.get("/api/market/closes").json()
    assert [s["symbol"] for s in got["stocks"]] == ["AAA"] and got["splits"] == []


@pytest.fixture
async def client_with_screen(engine: AsyncEngine, database_url, tmp_path, monkeypatch):
    from halal_trader import config

    await _screen(engine, AAA="halal")
    await _put(engine, "AAA", MONDAY, 10.0, 10.0)

    async def none(self: Any, symbols: Any, **_: Any) -> list[Split]:
        return []

    monkeypatch.setattr(AlpacaMarketData, "splits", none)
    monkeypatch.setattr("halal_trader.market_hours.today_eastern", lambda: MONDAY)
    monkeypatch.setenv("ALPACA_API_KEY", "test")
    monkeypatch.setenv("ALPACA_SECRET_KEY", "test")
    monkeypatch.setenv("LOG_DIR", str(tmp_path / "logs"))
    monkeypatch.setenv("DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setattr(config, "_settings", None)
    with TestClient(web_app.create_app()) as c:
        yield c
    config._settings = None
