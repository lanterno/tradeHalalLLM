"""A stale figure is missing, a person is one person, and a new publisher is no burst of news."""

from __future__ import annotations

from datetime import UTC, date, datetime, timedelta
from typing import Any

import numpy as np
import pytest
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncEngine

from halal_trader.events.store import EventRecord, EventRecorder
from halal_trader.foresight import data
from halal_trader.foresight.data import (
    INSIDER_WINDOW,
    burst,
    load_extras,
    on_the_year,
    people_in_window,
    still_good,
    whole_years,
)
from tests.agent._support import panel


def _row(length: int, entered: dict[int, float]) -> Any:
    out = np.full((1, length), np.nan, dtype=np.float32)
    for t, value in entered.items():
        out[0, t] = value
    return out


def test_growth_needs_a_figure_from_about_a_year_before() -> None:
    quarterly = {t: 100.0 + t / 10 for t in range(0, 600, 63)}
    whole = on_the_year(_row(600, quarterly))[0]
    assert np.isnan(whole[:252]).all() and whole[599] == pytest.approx(100 * (156.7 / 131.5 - 1))
    # iRhythm: on a screen in 2021, off it, and back in 2026 with "+182%".
    gone = on_the_year(_row(600, {0: 265.0, 590: 747.0}))[0]
    assert np.isnan(gone).all()


def test_a_quarters_sales_with_the_dates_of_a_year_are_not_a_years() -> None:
    entered = {0: 7000.0, 63: 7100.0, 126: 1831.0, 189: 1831.0, 252: 9100.0}
    kept = whole_years(_row(300, entered))[0]
    assert np.flatnonzero(np.isfinite(kept)).tolist() == [0, 63, 252]
    fell = whole_years(_row(300, {0: 100.0, 63: 60.0}))[0]  # a bad year is still one
    assert fell[63] == 60


def test_a_surprise_ends_with_the_next_report_or_with_its_quarter() -> None:
    value = np.ones((1, 5), dtype=np.float32)
    age = np.array([[10, 66, 66, 81, 40]], dtype=np.float32)
    since = np.array([[10, 12, np.nan, 81, 30]], dtype=np.float32)  # the last: a sales update
    good = np.isfinite(still_good(value, age, since))[0]
    assert good.tolist() == [True, False, True, False, True]


def test_one_seller_on_ten_days_is_one_person() -> None:
    n = INSIDER_WINDOW
    seen = {(0, t): {"cfo"} for t in range(70, 80)} | {(0, 75): {"cfo", "ceo"}}
    got = people_in_window(seen, (1, 200), n)[0]
    assert np.isnan(got[: n - 1]).all()
    assert [got[t] for t in (69, 70, 75, 79, 74 + n, 75 + n, 79 + n - 1, 79 + n)] == [
        0, 1, 2, 2, 2, 1, 1, 0,
    ]  # fmt: skip


def test_a_second_publisher_is_no_burst_of_news() -> None:
    days = 200
    old, new = (np.zeros((2, days), dtype=np.float32) for _ in range(2))
    old[:, :120] = 1  # one headline a day to column 119
    new[:, 100:] = 3  # and three a day by another from column 100
    new[1, 190:] = 9
    got = burst([(old, 0, 118), (new, 100, days)])
    assert got[0, 25:185] == pytest.approx(1.0, abs=0.01)
    assert got[1, 195] > 2 and np.isnan(got[0, :19]).all()
    new[:, 190:] = 0  # a feed that stopped is not known to be quiet
    assert np.isnan(burst([(old, 0, 118), (new, 100, days)])[:, 195:]).all()


async def test_sales_under_a_plan_and_another_companys_news_are_told_apart(
    engine: AsyncEngine, monkeypatch: pytest.MonkeyPatch
) -> None:
    p = panel(days=200)
    monkeypatch.setattr(data, "FISCAL_FROM", p.days[100])
    monkeypatch.setattr(data, "BENZINGA_TO", p.days[118])

    def at(t: int) -> datetime:
        return datetime.combine(p.days[t], datetime.min.time(), UTC) + timedelta(hours=17)

    def news(n: int, t: int, headline: str, publisher: str) -> EventRecord:
        payload = {"headline": headline, "publisher": publisher}
        return EventRecord("alpaca", f"{n}-{t}", "news", "S00", at(t), at(t), payload)

    def sale(n: int, t: int, who: str, plan: bool | None) -> EventRecord:
        payload = {"owners": [who], "plan_10b5_1": plan}
        return EventRecord("sec_form4", str(n), "insider_sell", "S00", at(t), at(t), payload)

    async with engine.begin() as conn:
        await conn.execute(
            text(
                "INSERT INTO market_assets (symbol, name, exchange, tradable, fractionable, "
                "status, synced_at) VALUES ('S00', 'Roper Technologies, Inc.', 'NYSE', true, "
                "true, 'active', now())"
            )
        )
        await conn.execute(
            text(
                "INSERT INTO halal_screen_results (as_of, symbol, cik, sic_description, verdict, "
                "reasons, metrics, method, screened_at) "
                "VALUES (:d, 'S00', 1, '', 'halal', '[]', '{}', 't', now())"
            ),
            {"d": date(2020, 6, 1)},
        )
    await EventRecorder(engine, raise_errors=True).record(
        [news(1, t, "PowerPlan Hosts a Conference", "benzinga") for t in range(120)]
        + [news(2, t, "Roper Technologies Wins", "fiscal.ai") for t in range(100, 200)]
        + [news(3, t, "Roche Wins", "fiscal.ai") for t in range(190, 200)]
        + [sale(1, 150, "a", True), sale(2, 150, "b", None), sale(3, 151, "b", False)]
    )
    x = await load_extras(engine, p)
    burst_of = x["news_burst"][p.row["S00"]]
    assert burst_of[30:] == pytest.approx(1.0, abs=0.01)
    assert x["insider_sells"][p.row["S00"], 151] == 2
    assert np.isnan(x["insider_sells"][p.row["S00"], 152:]).all()  # past the newest file
