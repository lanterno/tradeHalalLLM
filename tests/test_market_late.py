"""Is a market page older than it should be: portfolio/late.py, and the routes that say it."""

from __future__ import annotations

import asyncio
from datetime import date, datetime
from types import SimpleNamespace
from typing import Any

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncEngine

from halal_trader import market_hours
from halal_trader.market_hours import MARKET_TZ
from halal_trader.portfolio import late
from halal_trader.web import app as web_app


def ny(at: str) -> datetime:
    return datetime.fromisoformat(at).replace(tzinfo=MARKET_TZ)


# 2026-12-24 closed at 13:00 and the 25th is a holiday; the 28th is a Monday.
@pytest.mark.parametrize(
    ("now", "owed", "closed"),
    [
        ("2026-12-26T12:00", "2026-12-24", "2026-12-24"),  # a Saturday, a holiday behind it
        ("2026-12-24T13:59", "2026-12-23", "2026-12-23"),  # the first hour after a half day
        ("2026-12-24T14:00", "2026-12-23", "2026-12-24"),
        ("2026-12-24T23:30", "2026-12-24", "2026-12-24"),  # the evening run's grace is over
        ("2026-12-28T16:59", "2026-12-24", "2026-12-24"),
        ("2026-12-28T17:00", "2026-12-24", "2026-12-28"),
        ("2026-12-28T23:29", "2026-12-24", "2026-12-28"),
        ("2026-12-29T07:00", "2026-12-28", "2026-12-28"),
    ],
)
def test_which_session_was_due(now: str, owed: str, closed: str) -> None:
    assert late.owed_close(ny(now)) == date.fromisoformat(owed)
    assert late.closed_session(ny(now)) == date.fromisoformat(closed)


def test_prices_a_session_behind_are_said_so() -> None:
    due = date(2026, 12, 24)
    assert late.prices("2026-12-24", due) is None
    assert late.prices(None, due) is None
    assert late.prices("2026-12-23", due) == (
        "These prices are from Wednesday 23 December. Newer ones have not come yet."
    )


def test_a_screen_is_late_after_ten_days() -> None:
    assert late.screen("2026-12-12", ny("2026-12-22T23:00")) is None
    said = "The halal list is from 12 December and is due again."
    assert late.screen("2026-12-12", ny("2026-12-23T00:10")) == said


def test_the_opening_says_which_part_is_missing() -> None:
    def said(session: str, now: str, news: str, live: bool = False) -> str | None:
        return late.opening(session, live=live, news=ny(news), now=ny(now))

    tuesday = "2026-12-29T08:00"
    assert said("2026-12-28", tuesday, "2026-12-28T20:00") is None
    assert said("2026-12-24", tuesday, "2026-12-28T20:00") == (
        "This is Thursday 24 December. The session after it has not come yet."
    )
    # News since the open of the trading day before is enough.
    assert said("2026-12-28", tuesday, "2026-12-24T09:30") is None
    quiet = 'No news has reached us since 22 December, so "no news" here may be wrong.'
    assert said("2026-12-28", tuesday, "2026-12-22T22:00") == quiet
    assert said("2026-12-29", "2026-12-29T11:00", "2026-12-22T22:00", live=True) == quiet
    assert late.opening("2026-12-28", live=False, news=None, now=ny(tuesday)) is None


async def test_the_newest_news_is_not_one_dated_ahead(engine: AsyncEngine) -> None:
    now = ny("2026-12-28T12:00")
    assert await late.newest_news(engine, now) is None
    async with engine.begin() as conn:
        for i, (kind, at) in enumerate(
            [
                ("news", "2026-12-23T10:00"),
                ("8-k", "2026-12-28T10:00"),
                ("news", "2027-06-01T00:00"),
            ]
        ):
            await conn.execute(
                text(
                    "INSERT INTO events (source, source_id, kind, symbol, published_at, seen_at) "
                    "VALUES ('t', :i, :k, 'AAA', :a, now())"
                ),
                {"i": str(i), "k": kind, "a": ny(at)},
            )
    assert await late.newest_news(engine, now) == ny("2026-12-23T10:00")


# ── the routes ──────────────────────────────────────────────────────


@pytest.fixture
def client(database_url, tmp_path, monkeypatch):
    monkeypatch.setenv("LOG_DIR", str(tmp_path / "logs"))
    monkeypatch.setenv("DATA_DIR", str(tmp_path / "data"))
    from halal_trader import config

    monkeypatch.setattr(config, "_settings", None)
    monkeypatch.setattr(market_hours, "now_eastern", lambda: ny("2026-12-29T08:00"))
    with TestClient(web_app.create_app()) as c:
        yield c
    config._settings = None


LINE = "These prices are from Thursday 24 December. Newer ones have not come yet."


def _answers(monkeypatch: pytest.MonkeyPatch, target: str, value: Any) -> None:
    async def build(*_: Any, **__: Any) -> Any:
        await asyncio.sleep(0)
        return value

    monkeypatch.setattr(target, build)


@pytest.mark.parametrize(
    ("session", "screen", "said"),
    [
        ("2026-12-28", "2026-12-26", None),
        ("2026-12-24", "2026-12-01", LINE),  # one sentence: the prices come first
        ("2026-12-28", "2026-12-01", "The halal list is from 1 December and is due again."),
    ],
)
def test_find_and_the_board_say_when_they_are_late(
    client, monkeypatch, session: str, screen: str, said: str | None
) -> None:
    answer = {"session": session, "screen": screen, "complete": True}
    _answers(monkeypatch, "halal_trader.find.table.build", answer)
    _answers(monkeypatch, "halal_trader.portfolio.market_board.build", answer)
    assert client.get("/api/market/find").json()["late"] == said
    board = client.get("/api/market/board").json()
    assert board["late"] == said and board["market"]["open"] is False


def test_an_answer_that_is_not_there_is_not_late(client) -> None:
    for path in ("find", "board", "opening"):
        body = client.get(f"/api/market/{path}").json()
        assert "unavailable" in body and body["late"] is None, path


def test_the_opening_carries_its_sentence(client, monkeypatch) -> None:
    value = {"session": "2026-12-24", "live": False}
    _answers(monkeypatch, "halal_trader.lab.opening.build", value)
    said = "This is Thursday 24 December. The session after it has not come yet."
    for _ in range(2):  # made, then kept
        assert client.get("/api/market/opening").json()["late"] == said


@pytest.mark.parametrize(
    ("mine", "market", "said"),
    [
        ("2026-12-28", "2026-12-28", None),
        ("2026-12-24", "2026-12-24", LINE),
        ("2026-12-02", "2026-12-28", None),  # it stopped trading: nothing of ours is late
        (None, None, None),
    ],
)
def test_a_stocks_page_is_late_only_when_the_market_is(
    client, monkeypatch, mine: str | None, market: str | None, said: str | None
) -> None:
    page = {
        "symbol": "AAA",
        "quote": {"session": mine} if mine else None,
        "market_session": market,
        "halal": {"verdict": "halal", "screen": "2026-12-26"},
    }
    fake = SimpleNamespace(aclose=lambda: asyncio.sleep(0))
    monkeypatch.setattr(
        "halal_trader.data.alpaca_market.AlpacaMarketData.from_settings", lambda _: fake
    )
    _answers(monkeypatch, "halal_trader.portfolio.stock_page.page", page)
    body = client.get("/api/market/stock/AAA").json()
    assert body["late"] == said and "market_session" not in body
