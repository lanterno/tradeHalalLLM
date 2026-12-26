"""The readings' record: each stance against the average halal stock, months later."""

from __future__ import annotations

import json
from datetime import UTC, date, datetime

from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncEngine

from halal_trader.portfolio import stock_record
from halal_trader.portfolio.stock_record import months_after, right

START = date(2026, 3, 13)  # a Friday
THREE = date(2026, 6, 12)  # the session on or before 13 June
SIX = date(2026, 9, 11)


def test_months_are_calendar_months_ending_inside_the_month() -> None:
    assert months_after(date(2026, 8, 31), 6) == date(2027, 2, 28)
    assert months_after(date(2026, 12, 19), 3) == date(2027, 3, 19)
    assert months_after(START, 12) == date(2027, 3, 13)


def test_a_stance_is_right_when_the_difference_is_on_its_side() -> None:
    assert right("ahead", 0.01, 3) and not right("ahead", -0.01, 3)
    assert right("behind", -0.01, 12) and not right("behind", 0.0, 12)
    assert right("level", 0.03, 3) and not right("level", 0.031, 3)
    assert right("level", -0.05, 12)
    assert right("well_ahead", 0.06, 12) and not right("well_ahead", 0.04, 12)
    assert right("well_behind", -0.041, 6)
    assert right("buy", 0.5, 3) is None


async def _bars(engine: AsyncEngine, rows: list[tuple[str, date, float]]) -> None:
    async with engine.begin() as conn:
        for symbol, day, close in rows:
            await conn.execute(
                text(
                    "INSERT INTO daily_bars (symbol, day, adjustment, open, high, low, close, "
                    "volume, fetched_at) VALUES (:s, :d, 'all', :c, :c, :c, :c, 1, now())"
                ),
                {"s": symbol, "d": day, "c": close},
            )


async def _halal(engine: AsyncEngine, symbols: list[str], *, verdict: str = "halal") -> None:
    async with engine.begin() as conn:
        for s in symbols:
            await conn.execute(
                text(
                    "INSERT INTO halal_screen_results (as_of, symbol, sic_description, verdict, "
                    "reasons, metrics, method, screened_at) "
                    "VALUES (:d, :s, '', :v, '[]', '{}', 'test', now())"
                ),
                {"d": START, "s": s, "v": verdict},
            )


async def _reading(engine: AsyncEngine, symbol: str, stance: str, **basis: object) -> None:
    async with engine.begin() as conn:
        await conn.execute(
            text(
                "INSERT INTO stock_readings (symbol, layer, written_at, model, prompt_version, "
                "price, stance, summary, body, basis, cost_usd) VALUES (:s, :l, :w, 'm', 'p', "
                "100, :st, 's', 'b', CAST(:b AS JSONB), 0)"
            ),
            {
                "s": symbol,
                "l": basis.pop("layer", "deep"),
                "w": datetime(2026, 3, 13, 21, 0, tzinfo=UTC),
                "st": stance,
                "b": json.dumps({"session": START.isoformat(), **basis}),
            },
        )


async def test_each_reading_is_scored_against_the_halal_average(engine: AsyncEngine) -> None:
    await _halal(engine, ["MU", "AAA", "BBB"])
    await _halal(engine, ["CCC"], verdict="not_halal")
    await _bars(
        engine,
        [
            ("MU", START, 100.0),
            ("MU", THREE, 120.0),
            ("AAA", START, 50.0),
            ("AAA", THREE, 55.0),
            ("BBB", START, 10.0),
            ("BBB", THREE, 10.0),
            ("CCC", START, 10.0),
            ("CCC", THREE, 30.0),  # not halal: not in the average
            ("BBB", date(2026, 6, 15), 10.0),  # the 13th is a Saturday: Monday's bars are in
        ],
    )
    await _reading(engine, "MU", "behind")
    await _reading(engine, "AAA", "level", layer="note", revised=False)  # not counted
    out = await stock_record.record(engine, "MU", today=date(2026, 7, 1))
    assert out["readings"] == 1
    [mine] = out["this_stock"]
    three, six, twelve = mine["checks"]
    # MU +20%, the average of MU, AAA and BBB (+20%, +10%, 0%) +10%.
    assert three["average"] == 0.1 and three["names"] == 3
    assert three["stock"] == 0.2 and three["relative"] == 0.1
    assert three["right"] is False  # it said behind
    assert six == {"months": 6, "on": "2026-09-13", "pending": True}
    assert twelve["pending"]
    assert out["all"][0] == {"months": 3, "checked": 1, "right": 0}
    assert out["next_check"] == "2026-09-13"


async def test_a_check_waits_for_its_bars(engine: AsyncEngine) -> None:
    await _halal(engine, ["MU"])
    await _bars(engine, [("MU", START, 100.0), ("MU", date(2026, 5, 1), 90.0)])
    await _reading(engine, "MU", "behind")
    out = await stock_record.record(engine, "MU", today=date(2026, 7, 1))
    # The 3-month date has passed, but the newest bar stored is May's.
    assert out["this_stock"][0]["checks"][0]["pending"]
    assert out["all"][0]["checked"] == 0


async def test_without_readings_the_record_is_empty(engine: AsyncEngine) -> None:
    out = await stock_record.record(engine, "MU", today=date(2026, 7, 1))
    assert out["readings"] == 0 and out["this_stock"] == [] and out["next_check"] is None


async def test_readings_before_and_after_the_repair_are_counted_apart(engine: AsyncEngine) -> None:
    from halal_trader.core.repair import Repair

    await _halal(engine, ["AAA", "BBB"])
    await _bars(
        engine,
        [(s, d, c) for s, last in (("AAA", 120.0), ("BBB", 100.0)) for d, c in
         ((START, 100.0), (THREE, last))],
    )  # fmt: skip
    await _bars(engine, [("AAA", date(2026, 6, 15), 120.0)])
    await _reading(engine, "AAA", "ahead")
    for mark, side in ((date(2026, 3, 14), "before"), (START, "after")):
        got = await stock_record.record(engine, "AAA", today=date(2026, 6, 20), mark=Repair(mark))
        checked = {k: v[0]["checked"] for k, v in got["sides"].items()}
        assert checked == {"before": 0, "after": 0} | {side: 1}
        assert got["repair"]["on"] == mark.isoformat() and "last close" in got["repair"]["line"]
    whole = await stock_record.record(engine, "AAA", today=date(2026, 6, 20), mark=Repair(None))
    assert (
        whole["repair"]["on"] is None and whole["sides"] == {} and whole["all"][0]["checked"] == 1
    )
