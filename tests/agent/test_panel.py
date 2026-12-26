"""What the panel says of results, share classes and prices, from stored rows to a page."""

from __future__ import annotations

from dataclasses import replace
from datetime import UTC, date, datetime
from typing import Any

import numpy as np
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncEngine

from halal_trader.agent import briefing, ideas, panel, runner
from halal_trader.agent.panel import load_panel, results_times
from halal_trader.events.daily import FILINGS_NEAR
from halal_trader.events.history import _mark
from halal_trader.events.store import EventRecord, EventRecorder
from tests.agent._support import panel as walks

DAYS = [date(2026, 12, d) for d in (14, 15, 16, 17, 18, 21, 22, 23, 24)]


def at(month: int, day: int, hour: int = 13) -> datetime:
    return datetime(2026, month, day, hour, 30, tzinfo=UTC)


def test_results_are_dated_by_whichever_came_first() -> None:
    # The usual order; a 10-Q the evening before its 8-K (FCN); the same with a sales update a
    # fortnight earlier (RRC); a second 2.02 filing on the same quarter.
    assert results_times([at(10, 27)], [at(10, 28)]) == ({at(10, 27)}, set())
    assert results_times([at(10, 30)], [at(10, 29)]) == ({at(10, 29)}, set())
    assert results_times([at(10, 14), at(10, 28)], [at(10, 27)])[0] == {at(10, 14), at(10, 27)}
    assert results_times([at(10, 27), at(11, 9)], [at(10, 28)])[0] == {at(10, 27)}


def test_a_quarter_no_filing_of_results_told_of_is_known_by_its_report() -> None:
    told, untold = results_times([at(1, 27), at(4, 22)], [at(2, 17), at(4, 24), at(10, 21)])
    assert told == {at(1, 27), at(4, 22)} and untold == {at(10, 21)}


async def _store(engine: AsyncEngine, prices: dict[str, float], ciks: dict[str, int]) -> None:
    async with engine.begin() as conn:
        for symbol, cik in ciks.items():
            await conn.execute(
                text(
                    "INSERT INTO halal_screen_results (as_of, symbol, cik, sic_description, "
                    "verdict, reasons, metrics, method, screened_at) "
                    "VALUES ('2026-12-14', :s, :c, '', 'halal', '[]', '{}', 't', now())"
                ),
                {"s": symbol, "c": cik},
            )
        for symbol, price in {"SPY": 700.0, "SPUS": 55.0, **prices}.items():
            for k, day in enumerate(DAYS):
                for how, value in (("all", price + k), ("raw", 4 * (price + k))):
                    await conn.execute(
                        text(
                            "INSERT INTO daily_bars (symbol, day, adjustment, open, high, low, "
                            "close, volume, fetched_at) "
                            "VALUES (:s, :d, :a, :p, :p, :p, :p, :v, now())"
                        ),
                        {"s": symbol, "d": day, "a": how, "p": value, "v": 1e7 + len(symbol)},
                    )


async def test_results_filed_this_evening_are_known_to_the_next_page(engine: AsyncEngine) -> None:
    """They were read about every eight days, and the panel only with a new day of bars."""
    await _store(engine, {"CTAS": 100.0, "GOOG": 300.0, "GOOGL": 300.0}, {"CTAS": 1, "GOOG": 2})
    panels = runner.Panels(engine)
    before = await panels()
    assert before.latest("CTAS")["days_since_results"] is None  # not 999
    assert before.filings_read is None

    results = {"items": ["2.02", "9.01"]}
    await EventRecorder(engine).record(
        [EventRecord("sec", "a", "8-k", "CTAS", at(12, 17), at(12, 17), results)]
    )
    assert (await panels()) is before  # the reading is not finished
    await _mark(engine, FILINGS_NEAR, "2026-12-24", 1)
    after = await panels()
    latest = after.latest("CTAS")
    assert latest["days_since_results"] == 5 and latest["results_move"] is not None
    assert after.filings_read is not None and await panels() is after
    assert "from SEC filings read" in briefing.market(after)


async def test_both_share_classes_report_and_one_stands_on_the_page(engine: AsyncEngine) -> None:
    await _store(engine, {"GOOG": 300.0, "GOOGL": 301.0}, {"GOOG": 2, "GOOGL": 2})
    results = {"items": ["2.02"]}
    await EventRecorder(engine).record(
        [EventRecord("sec", "a", "8-k", "GOOG", at(12, 17), at(12, 17), results)]
    )
    p = await load_panel(engine)
    assert [p.latest(s)["days_since_results"] for s in ("GOOG", "GOOGL")] == [5, 5]
    assert p.classes("GOOGL") == ["GOOGL", "GOOG"]
    p._cache["dollar_volume"] = p.close * p.volume / 1e6  # 20 sessions are not stored here
    assert ideas.buyable(p)[p.row["GOOG"], -1]
    listed = briefing.page(p, set())
    assert "\nGOOGL\t" in listed and "\nGOOG\t" not in listed


async def test_a_ticker_starts_with_the_company_it_names(engine: AsyncEngine, monkeypatch) -> None:
    monkeypatch.setattr(panel, "BARS_FROM", {"DLPH": date(2026, 12, 17)})
    await _store(engine, {"DLPH": 50.0}, {"DLPH": 1})
    p = await load_panel(engine)
    closes = p.close[p.row["DLPH"]]
    assert np.isnan(closes[:3]).all() and np.isfinite(closes[3:]).all()
    assert np.isnan(p.feature("ret_1")[p.row["DLPH"], 3])


def test_the_five_dollar_rule_reads_the_price_as_traded() -> None:
    """NVIDIA cost over 95 dollars all through 2017, and later splits made that under 5."""
    p = walks(days=60)
    p.close[0], p.volume[0] = 4.0, 1e8
    p = replace(p, _cache={})
    assert not ideas.buyable(p)[0, -1]
    assert ideas.buyable(replace(p, raw_close=p.close * 40))[0, -1]


def test_a_day_with_only_the_report_on_file_has_an_age_and_no_move() -> None:
    p = walks(days=60)
    p.results[:] = False
    p.results[0, 10] = True
    reported = np.zeros_like(p.results)
    reported[0, 40] = True
    p = replace(p, reported=reported, _cache={})
    age, move = p.feature("days_since_results")[0], p.feature("results_move")[0]
    assert np.isnan(age[9]) and age[39] == 29 and age[59] == 19
    assert np.isfinite(move[39]) and np.isnan(move[59])


def test_a_short_session_is_named_where_its_volume_is_shown() -> None:
    p: Any = walks(days=60)
    assert "short session" not in briefing.market(p)
    p.days[-1] = date(2026, 12, 24)
    assert "(a short session, closed at 13:00" in briefing.market(p)
