"""The home page's market boxes: the halal stocks that moved and traded most."""

from __future__ import annotations

from datetime import date, datetime, timedelta

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncEngine

from halal_trader.data.alpaca_market import DailyBar
from halal_trader.market_hours import MARKET_TZ
from halal_trader.portfolio import market_board
from halal_trader.web import app as web_app

SESSION = date(2026, 12, 18)  # a Friday


def _bars(symbol: str, closes: list[float], volumes: list[float]) -> list[DailyBar]:
    days = [SESSION - timedelta(days=len(closes) - 1 - i) for i in range(len(closes))]
    return [
        DailyBar(symbol, d, c, c, c, c, v, None, None)
        for d, c, v in zip(days, closes, volumes, strict=True)
    ]


def _rank(bars: list[DailyBar], issuers: dict[str, int | None] | None = None) -> dict:
    symbols = {b.symbol for b in bars}
    return market_board.rank(
        bars,
        names={s: f"{s} Corp" for s in symbols},
        sics=dict.fromkeys(symbols, "Services-Prepackaged Software"),
        issuers=issuers or {},
    )


def test_a_line_reads_the_change_the_dollars_and_the_volume_against_usual() -> None:
    ranked = _rank(_bars("RBRK", [100.0] * 20 + [110.0], [1_000.0] * 20 + [3_000.0]))

    [line] = ranked["rows"]
    assert ranked["session"] == SESSION
    assert line["change"] == pytest.approx(0.10)
    assert line["traded"] == pytest.approx(330_000.0)
    assert line["vs_usual"] == pytest.approx(3.0)
    assert line["sector"] == "Software & internet" and line["name"] == "RBRK Corp"
    assert len(line["closes"]) == market_board.SPARK_SESSIONS


def test_only_symbols_with_a_bar_on_the_latest_session_count() -> None:
    late = _bars("HALT", [10.0, 11.0], [5.0, 5.0])[:1]  # stopped a session early
    ranked = _rank(_bars("AAPL", [100.0, 101.0], [10.0, 10.0]) + late)

    assert [r["symbol"] for r in ranked["rows"]] == ["AAPL"]


def test_a_new_listing_has_no_usual_volume_yet() -> None:
    [line] = _rank(_bars("NEW", [10.0] * 5, [100.0] * 5))["rows"]
    assert line["vs_usual"] is None


def test_two_share_classes_of_one_issuer_show_once() -> None:
    bars = _bars("GOOGL", [100.0, 101.0], [50.0, 50.0]) + _bars(
        "GOOG", [100.0, 102.0], [10.0, 10.0]
    )
    ranked = _rank(bars, issuers={"GOOGL": 1652044, "GOOG": 1652044})
    assert [r["symbol"] for r in ranked["rows"]] == ["GOOGL"]  # it traded more dollars


def test_the_board_ranks_rises_falls_and_dollars_and_keeps_eight() -> None:
    bars: list[DailyBar] = []
    for i in range(12):  # 12 risers, +1% .. +12%
        bars += _bars(f"U{i:02}", [100.0, 101.0 + i], [1.0, 1.0 + i])
    bars += _bars("DOWN", [100.0, 90.0], [1.0, 1.0])
    bars += _bars("FLAT", [100.0, 100.0], [1.0, 1e6])

    view = market_board.board_view(_rank(bars), now=datetime(2026, 12, 19, 9, 0, tzinfo=MARKET_TZ))

    assert (view["rose"], view["fell"], view["count"]) == (12, 1, 14)
    assert [r["symbol"] for r in view["rising"]][:2] == ["U11", "U10"] and len(view["rising"]) == 8
    assert [r["symbol"] for r in view["falling"]] == ["DOWN"]
    assert view["traded"][0]["symbol"] == "FLAT"
    assert view["session"] == "2026-12-18" and view["complete"] is True


@pytest.mark.parametrize(
    ("now", "complete"),
    [
        (datetime(2026, 12, 18, 15, 59, tzinfo=MARKET_TZ), False),
        (
            datetime(2026, 12, 18, 16, 15, tzinfo=MARKET_TZ),
            False,
        ),  # its last minutes not readable yet
        (datetime(2026, 12, 18, 16, 16, tzinfo=MARKET_TZ), True),
    ],
)
def test_a_session_is_complete_sixteen_minutes_after_its_close(
    now: datetime, complete: bool
) -> None:
    assert market_board.session_complete(SESSION, now) is complete


@pytest.mark.parametrize(
    ("now", "expected"),
    [
        # Friday in the session: open until 16:00
        (
            "2026-12-18T11:00",
            {"open": True, "closes_at": "2026-12-18T16:00:00-05:00", "opens_at": None},
        ),
        # Friday before the bell
        (
            "2026-12-18T08:00",
            {"open": False, "closes_at": None, "opens_at": "2026-12-18T09:30:00-05:00"},
        ),
        # Friday evening: Monday's open
        (
            "2026-12-18T17:00",
            {"open": False, "closes_at": None, "opens_at": "2026-12-21T09:30:00-05:00"},
        ),
        # Christmas Eve closes early; Christmas Day is a holiday
        (
            "2026-12-24T12:00",
            {"open": True, "closes_at": "2026-12-24T13:00:00-05:00", "opens_at": None},
        ),
        (
            "2026-12-25T10:00",
            {"open": False, "closes_at": None, "opens_at": "2026-12-28T09:30:00-05:00"},
        ),
    ],
)
def test_the_clock_says_open_or_when_it_opens(now: str, expected: dict) -> None:
    at = datetime.fromisoformat(now).replace(tzinfo=MARKET_TZ)
    assert market_board.clock(at) == expected


class FakeMarket:
    def __init__(self, bars: list[DailyBar]) -> None:
        self.bars = bars
        self.asked: list[str] = []

    async def daily_bars(self, symbols, *, start, adjustment):
        assert adjustment == "all"  # a split must not read as a crash
        self.asked = sorted(symbols)
        return [b for b in self.bars if b.symbol in self.asked]


async def _seed(engine: AsyncEngine) -> None:
    async with engine.begin() as conn:
        await conn.execute(
            text(
                "INSERT INTO halal_screen_results (as_of, symbol, sic_description, verdict, "
                "reasons, metrics, method, screened_at) VALUES ('2026-12-17', :s, :sic, :v, '[]', "
                "'{}', 'test', now())"
            ),
            [
                {"s": "AAPL", "sic": "Electronic Computers", "v": "halal"},
                {"s": "MU", "sic": "Semiconductors & Related Devices", "v": "halal"},
                {"s": "BANK", "sic": "National Commercial Banks", "v": "not_halal"},
            ],
        )
        await conn.execute(
            text(
                "INSERT INTO market_assets (symbol, name, exchange, tradable, fractionable, "
                "status, synced_at) VALUES ('AAPL', 'Apple Inc. Common Stock', 'NASDAQ', "
                "true, true, 'active', now())"
            )
        )


async def test_the_board_asks_only_for_the_halal_names(engine: AsyncEngine) -> None:
    await _seed(engine)
    market = FakeMarket(
        _bars("AAPL", [100.0, 103.0], [10.0, 10.0])
        + _bars("MU", [100.0, 94.0], [10.0, 10.0])
        + _bars("BANK", [100.0, 150.0], [10.0, 10.0])
    )

    board = await market_board.build(
        engine, None, market=market, now=datetime(2026, 12, 18, 12, 0, tzinfo=MARKET_TZ)
    )

    assert market.asked == ["AAPL", "MU"]
    assert board["screen"] == "2026-12-17" and board["screened"] == 2
    assert [r["name"] for r in board["rising"]] == ["Apple Inc."]
    assert [r["symbol"] for r in board["falling"]] == ["MU"]
    assert board["complete"] is False  # noon: the session is still open


async def test_no_fresh_screen_means_no_board(engine: AsyncEngine) -> None:
    board = await market_board.build(
        engine, None, market=FakeMarket([]), now=datetime(2026, 12, 18, 12, 0, tzinfo=MARKET_TZ)
    )
    assert board == {"screen": None, "unavailable": "no fresh halal screen"}


@pytest.fixture
def client(database_url, tmp_path, monkeypatch):
    monkeypatch.setenv("LOG_DIR", str(tmp_path / "logs"))
    from halal_trader import config

    monkeypatch.setattr(config, "_settings", None)
    with TestClient(web_app.create_app()) as c:
        yield c
    config._settings = None


def test_the_endpoint_says_why_it_has_no_board(client) -> None:
    body = client.get("/api/market/board").json()
    assert body["unavailable"] == "no fresh halal screen"
    assert set(body["market"]) == {"open", "closes_at", "opens_at"}


def test_a_line_carries_its_halal_grade() -> None:
    bars = _bars("RBRK", [100.0, 110.0], [1_000.0, 1_000.0])
    [line] = market_board.rank(bars, names={}, sics={}, issuers={}, grades={"RBRK": "B+"})["rows"]
    assert line["grade"] == "B+"
    assert _rank(bars)["rows"][0]["grade"] is None
