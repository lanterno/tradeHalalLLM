"""Tests for :mod:`market_hours` — trading-day + close-time logic.

This module is the single source of truth for "is the market open?"
across the stocks bot. A wrong answer here means the bot trades on
holidays or skips half-days entirely.
"""

from __future__ import annotations

from datetime import UTC, date, datetime, time, timedelta

import pytest

from halal_trader.market_hours import (
    EARLY_CLOSE,
    EARLY_CLOSE_DATES,
    MARKET_CLOSE,
    MARKET_OPEN,
    MARKET_TZ,
    US_MARKET_HOLIDAYS,
    effective_close_time,
    is_trading_day,
    trading_day_end_utc,
    trading_day_start_utc,
)

# ── Constants ────────────────────────────────────────────────


def test_market_constants():
    """Pinned wire times so a typo doesn't break every cron job."""
    assert MARKET_OPEN == time(9, 30)
    assert MARKET_CLOSE == time(16, 0)
    assert EARLY_CLOSE == time(13, 0)
    assert str(MARKET_TZ) == "America/New_York"


def test_holidays_include_2026_set():
    """Sanity-check the 2026 holiday calendar — these dates can't trade."""
    assert date(2026, 1, 1) in US_MARKET_HOLIDAYS  # New Year's
    assert date(2026, 7, 3) in US_MARKET_HOLIDAYS  # Independence Day observed
    assert date(2026, 12, 25) in US_MARKET_HOLIDAYS  # Christmas


# ── is_trading_day ──────────────────────────────────────────


def test_weekday_is_trading_day():
    """A regular Tuesday in 2026 (no holiday) → trading day."""
    assert is_trading_day(date(2026, 5, 5)) is True


def test_saturday_not_trading_day():
    """Saturday is never a trading day, even on a non-holiday."""
    assert is_trading_day(date(2026, 5, 9)) is False


def test_sunday_not_trading_day():
    assert is_trading_day(date(2026, 5, 10)) is False


def test_holiday_not_trading_day():
    """A weekday on the holiday calendar → not a trading day."""
    assert is_trading_day(date(2026, 12, 25)) is False  # Christmas (Friday)


def test_early_close_day_is_still_trading_day():
    """Early-close days (Christmas Eve etc.) still trade — just shorter."""
    assert is_trading_day(date(2026, 12, 24)) is True


# ── effective_close_time ────────────────────────────────────


def test_regular_day_closes_at_4pm():
    assert effective_close_time(date(2026, 5, 5)) == MARKET_CLOSE


def test_early_close_day_closes_at_1pm():
    """Each documented early-close date returns the 1pm close."""
    for d in EARLY_CLOSE_DATES:
        assert effective_close_time(d) == EARLY_CLOSE, f"{d} should be early-close"


def test_holiday_close_time_falls_through_to_regular():
    """Holidays aren't special-cased — closed-day logic lives in
    `is_trading_day`. Calling close-time on a holiday returns 4pm."""
    assert effective_close_time(date(2026, 12, 25)) == MARKET_CLOSE


# ── UTC boundary helpers ────────────────────────────────────


def test_trading_day_start_returns_midnight_et_in_utc():
    """May 5 2026 midnight ET (EDT, UTC-4) → 04:00 UTC same day."""
    out = trading_day_start_utc(date(2026, 5, 5))
    assert out.tzinfo == UTC
    assert out.hour == 4  # midnight ET = 4:00 UTC during EDT


def test_trading_day_end_returns_next_midnight():
    """End is exclusive: midnight ET on the *following* day."""
    start = trading_day_start_utc(date(2026, 5, 5))
    end = trading_day_end_utc(date(2026, 5, 5))
    assert end - start == timedelta(days=1)


def test_dst_transition_jan_uses_est_offset():
    """In January (EST, UTC-5), midnight ET → 05:00 UTC."""
    out = trading_day_start_utc(date(2026, 1, 15))
    assert out.hour == 5


def test_calendar_walks_skip_weekends_and_holidays() -> None:
    from halal_trader.market_hours import (
        next_trading_day,
        previous_trading_day,
        trading_days_back,
    )

    thanksgiving = date(2026, 11, 26)
    assert thanksgiving in US_MARKET_HOLIDAYS
    assert next_trading_day(date(2026, 11, 25)) == date(2026, 11, 27)
    assert previous_trading_day(date(2026, 11, 27)) == date(2026, 11, 25)
    assert next_trading_day(date(2026, 10, 9)) == date(2026, 10, 12)  # Fri -> Mon
    assert previous_trading_day(date(2026, 10, 12)) == date(2026, 10, 9)
    assert trading_days_back(date(2026, 11, 30), 3) == [
        date(2026, 11, 25),
        date(2026, 11, 27),
        date(2026, 11, 30),
    ]
    assert trading_days_back(date(2026, 11, 29), 1) == [date(2026, 11, 27)]  # a Sunday


def test_history_matches_the_broker_calendar_session_counts() -> None:
    """2016-2027 sessions per year, as Alpaca's /v2/calendar gave them on 2026-10-10.

    Research walks these sessions back to 2016 (the news engine's minute-level
    history), so a missing holiday there shifts every later session by a day.
    """
    sessions = {
        2016: 252,
        2017: 251,
        2018: 251,
        2019: 252,
        2020: 253,
        2021: 252,
        2022: 251,
        2023: 250,
        2024: 252,
        2025: 250,
        2026: 251,
        2027: 251,
    }
    for year, expected in sessions.items():
        d, n = date(year, 1, 1), 0
        while d.year == year:
            n += is_trading_day(d)
            d += timedelta(days=1)
        assert n == expected, year


def test_one_off_closures_and_historic_half_days() -> None:
    assert not is_trading_day(date(2018, 12, 5))  # mourning, George H. W. Bush
    assert not is_trading_day(date(2025, 1, 9))  # mourning, Jimmy Carter
    assert effective_close_time(date(2018, 12, 24)) == EARLY_CLOSE
    assert effective_close_time(date(2020, 11, 27)) == EARLY_CLOSE
    assert effective_close_time(date(2021, 12, 23)) == MARKET_CLOSE  # Christmas observed Fri 24


@pytest.mark.parametrize(
    ("now", "closed"),
    [
        (datetime(2026, 12, 23, 10, 0), datetime(2026, 12, 22, 16, 0)),
        (datetime(2026, 12, 23, 16, 0), datetime(2026, 12, 23, 16, 0)),
        (datetime(2026, 12, 24, 14, 0), datetime(2026, 12, 24, 13, 0)),  # a half day
        (datetime(2026, 12, 28, 9, 30), datetime(2026, 12, 24, 13, 0)),  # over Christmas
    ],
)
def test_the_last_close(now: datetime, closed: datetime) -> None:
    from halal_trader.market_hours import last_close

    assert last_close(now.replace(tzinfo=MARKET_TZ)) == closed.replace(tzinfo=MARKET_TZ)
