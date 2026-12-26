"""One parser for Alpaca's snapshot, whatever shape the server sends."""

from __future__ import annotations

import pytest

from halal_trader.core.num import to_float
from halal_trader.trading.bars import Snapshot, parse_snapshot

CAMEL = {
    "latestTrade": {"p": 101.0},
    "latestQuote": {"bp": 100.9, "ap": 101.1},
    "minuteBar": {"c": 100.8},
    "dailyBar": {"o": 99.0, "c": 100.5, "v": 1_000_000},
    "prevDailyBar": {"c": 98.0},
}
SNAKE = {
    "latest_trade": {"price": 101.0},
    "latest_quote": {"bid_price": 100.9, "ask_price": 101.1},
    "minute_bar": {"close": 100.8},
    "daily_bar": {"open": 99.0, "close": 100.5, "volume": 1_000_000},
    "prev_daily_bar": {"close": 98.0},
}
EXPECTED = Snapshot(101.0, 100.9, 101.1, 100.8, 99.0, 100.5, 1_000_000.0, 98.0, None, 98.0)


def test_every_envelope_and_key_style_reads_the_same() -> None:
    for payload in (
        {"AAPL": CAMEL},
        {"AAPL": SNAKE},
        {"data": {"AAPL": CAMEL}},
        CAMEL,  # a single-symbol response, unkeyed
        {"aapl": CAMEL} | {"AAPL": CAMEL},
    ):
        assert parse_snapshot(payload, "AAPL") == EXPECTED


def _nvda(traded_at: str) -> dict[str, object]:
    """NVDA at the 09:30 look of 2026-12-24: Alpaca's daily bar is still the 23rd's."""
    return {
        "latestTrade": {"p": 140.19, "t": traded_at},
        "dailyBar": {"o": 133.9, "c": 140.81, "v": 5e6, "t": "2026-12-23T05:00:00Z"},
        "prevDailyBar": {"c": 134.93, "t": "2026-12-22T05:00:00Z"},
    }


def test_seconds_after_the_open_the_previous_close_is_yesterdays() -> None:
    """The bot read +3.8% where the truth was -0.4%, at every 09:30 look."""
    s = parse_snapshot({"NVDA": _nvda("2026-12-24T14:30:04.123456789Z")}, "NVDA")
    assert s is not None and s.prev_close == 140.81
    assert s.daily_open is None and s.daily_volume is None  # today has none yet
    assert s.daily_close == 140.81


def test_after_the_close_the_day_is_still_the_last_trades_own() -> None:
    """Friday evening or Sunday, the move is Friday's, from Thursday's close."""
    s = parse_snapshot(_nvda("2026-12-24T00:30:00Z"), "NVDA")  # 19:30 on the 23rd
    assert s is not None and s.prev_close == 134.93 and s.daily_open == 133.9


def test_the_reactors_move_is_todays_or_none(monkeypatch: pytest.MonkeyPatch) -> None:
    from datetime import date

    from halal_trader.trading.executor import TradeExecutor

    monkeypatch.setattr("halal_trader.market_hours.today_eastern", lambda: date(2026, 12, 24))
    executor = TradeExecutor.__new__(TradeExecutor)
    move = executor._extract_intraday_change_pct(_nvda("2026-12-24T14:30:04Z"), "NVDA")
    assert move == pytest.approx(140.19 / 140.81 - 1)
    # A last trade of the evening before confirms nothing about today.
    assert executor._extract_intraday_change_pct(_nvda("2026-12-24T00:30:00Z"), "NVDA") is None


def test_missing_and_unparseable_fields_are_none() -> None:
    s = parse_snapshot({"AAPL": {"latestTrade": {"p": "abc"}, "dailyBar": {"c": 50}}}, "AAPL")
    assert s is not None and s.last_trade is None and s.daily_close == 50.0
    assert parse_snapshot("garbage", "AAPL") is None
    assert parse_snapshot({"AAPL": "garbage"}, "AAPL") is None


def test_the_executor_prices_by_last_trade_then_minute_then_daily_close() -> None:
    from halal_trader.trading.executor import TradeExecutor

    price = TradeExecutor._extract_price
    assert price(None, {"AAPL": CAMEL}, "AAPL") == 101.0  # type: ignore[arg-type]
    no_trade = {k: v for k, v in CAMEL.items() if k != "latestTrade"}
    assert price(None, {"AAPL": no_trade}, "AAPL") == 100.8  # type: ignore[arg-type]
    only_daily = {"dailyBar": {"c": 100.5}}
    assert price(None, {"AAPL": only_daily}, "AAPL") == 100.5  # type: ignore[arg-type]
    assert price(None, {}, "AAPL") == 0.0  # type: ignore[arg-type]


def test_to_float() -> None:
    assert to_float("1.5") == 1.5 and to_float(0) == 0.0 and to_float(2) == 2.0
    assert to_float(None) is None and to_float("") is None
    assert to_float("n/a") is None and to_float({}) is None


def test_money_and_ratio_round_as_the_api_reports() -> None:
    from halal_trader.core.num import money, ratio, rounded

    assert money("12.345") == 12.35 and money(None) is None and money("x") is None
    assert ratio(0.1234567) == 0.12346
    assert rounded(1.23456, 3) == 1.235
