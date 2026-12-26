"""What the screen would say: asked for a rule or a few names, and never stored."""

from __future__ import annotations

import json
from datetime import date
from pathlib import Path

import pytest
from click.testing import CliRunner
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncEngine

from halal_trader.cli import cli
from halal_trader.compliance import businesses_read, preview
from halal_trader.compliance.fund_lists import Kept
from tests.test_compliance_screen import FakeSec
from tests.test_fund_lists import _csv, _tickers, houses

SCREEN = date(2026, 12, 18)
HELD = _tickers(200)


class Sec(FakeSec):
    def __init__(self, user_agent: str = "") -> None:
        pass

    async def aclose(self) -> None:
        pass


async def _seed(engine: AsyncEngine) -> None:
    """A screen of 40 names HLAL holds, SOFT (100k a share count of 1,000) and BANK, by v15."""
    rows = [(t, "halal", {"market_cap": 50_000.0 + i * 1_000}) for i, t in enumerate(HELD[:40])]
    rows += [("SOFT", "halal", {"market_cap": 100_000.0}), ("BANK", "not_halal", {})]
    async with engine.begin() as conn:
        await conn.execute(
            text(
                "INSERT INTO halal_screen_results (as_of, symbol, sic_description, verdict, "
                "reasons, metrics, method, screened_at) VALUES (:a, :s, '', :v, '[]', "
                "CAST(:m AS JSONB), 'aaoifi-sec-v15', now())"
            ),
            [{"a": SCREEN, "s": s, "v": v, "m": json.dumps(m)} for s, v, m in rows],
        )
        await conn.execute(
            text(
                "INSERT INTO daily_bars (symbol, day, adjustment, open, high, low, close, "
                "volume, fetched_at) VALUES (:s, :d, 'raw', 100, 100, 100, 100, 1, now())"
            ),
            [{"s": s, "d": SCREEN} for s in ("SOFT", "BANK", "SPY")],
        )


async def _stored(engine: AsyncEngine) -> tuple[int, int]:
    async with engine.connect() as conn:
        screens = (await conn.execute(text("SELECT count(*) FROM halal_screen_results"))).scalar()
        lists = (await conn.execute(text("SELECT count(*) FROM etf_holdings"))).scalar()
    return int(screens or 0), int(lists or 0)


@pytest.fixture(autouse=True)
def today(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(preview, "today_eastern", lambda: date(2026, 12, 24))
    monkeypatch.setitem(businesses_read.READ, 1, "Soft Inc.")


async def test_a_few_names_are_judged_beside_the_others_and_not_stored(
    engine: AsyncEngine, tmp_path: Path
) -> None:
    await _seed(engine)
    served = houses({"HLAL": _csv("HLAL", HELD, day="12/23/2026")})
    kept = Kept(tmp_path)
    (soft,), problems = await preview.look(Sec(), served, engine, kept, ["SOFT"])  # type: ignore[arg-type]
    # Alone it would pass: HLAL's range is sized by the screen's other names.
    assert soft.verdict == "not_halal" and soft.reasons[0].startswith("excluded by HLAL")
    assert [p.split("'")[0] for p in problems] == ["SPUS", "SPWO", "UMMA", "SPYM"]
    assert await _stored(engine) == (42, 0) and not kept.root.exists()


async def test_a_change_is_read_on_todays_lists_as_of_the_screens_own_day(
    engine: AsyncEngine, tmp_path: Path
) -> None:
    # Six days after the screen its house serves a list of the 23rd: today's, not "still to come".
    await _seed(engine)
    served = houses({"HLAL": _csv("HLAL", [*HELD, "SOFT"], day="12/23/2026")})
    p = await preview.preview(Sec(), served, engine, Kept(tmp_path))  # type: ignore[arg-type]
    assert "HLAL" not in {x.split("'")[0] for x in p.problems}
    assert p.as_of == SCREEN and p.screened == 42
    assert "SOFT" not in {c.symbol for c in p.changes}  # HLAL holds it
    assert await _stored(engine) == (42, 0)


def test_the_command_looks_at_the_symbols_and_stores_nothing(
    database_url: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import asyncio

    from sqlalchemy.ext.asyncio import create_async_engine

    async def with_engine[T](work) -> T:  # type: ignore[no-untyped-def]
        engine = create_async_engine(database_url)
        try:
            return await work(engine)
        finally:
            await engine.dispose()

    asyncio.run(with_engine(_seed))
    monkeypatch.setenv("DATA_DIR", str(tmp_path))
    monkeypatch.setattr("halal_trader.compliance.sec.SecClient", Sec)
    monkeypatch.setattr(
        "halal_trader.compliance.fund_lists.FundHouses",
        lambda: houses({"HLAL": _csv("HLAL", HELD, day="12/23/2026")}),
    )
    run = CliRunner().invoke(cli, ["compliance", "screen", "--symbols", "soft"])
    assert run.exit_code == 0, run.output
    assert "screened 1: 0 halal, 1 not halal, 0 doubtful (nothing stored)" in run.output
    assert "excluded by HLAL" in run.output
    assert asyncio.run(with_engine(_stored)) == (42, 0)


async def test_a_whole_screen_covers_the_stocks_whose_prices_are_kept_current(
    engine: AsyncEngine, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The table still holds the prices of 400 companies that left the universe, all stopping
    # on the days it was drawn again: screened with the others, they would stop the screen.
    from halal_trader.research import daily

    await _seed(engine)
    left = [f"L{chr(65 + i)}" for i in range(12)]
    async with engine.begin() as conn:
        await conn.execute(
            text(
                "INSERT INTO daily_bars (symbol, day, adjustment, open, high, low, close, "
                "volume, fetched_at) VALUES (:s, :d, 'raw', 100, 100, 100, 100, 1, now())"
            ),
            [{"s": s, "d": date(2026, 10, 7)} for s in left],
        )
    assert set(left) <= set(await daily.stocks_to_screen(engine, SCREEN))  # no universe drawn yet

    async def drawn(engine: object, today: date, *, top_n: int) -> list[str]:
        return ["SOFT", "BANK"]

    monkeypatch.setattr("halal_trader.data.universe.universe_at", drawn)
    assert await daily.stocks_to_screen(engine, SCREEN) == ["BANK", "SOFT"]


async def test_a_foreign_company_that_passes_is_listed_though_its_verdict_stays(
    engine: AsyncEngine, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from halal_trader.compliance.aaoifi import ScreenResult
    from halal_trader.compliance.foreign import FOREIGN_HELD_BACK, hold_back
    from halal_trader.compliance.runner import Screened

    await _seed(engine)
    adr = "not computable: market cap (foreign issuer: ADR ratio unknown)"
    async with engine.begin() as conn:
        await conn.execute(
            text(
                "UPDATE halal_screen_results SET verdict = 'doubtful', "
                "reasons = jsonb_build_array(CAST(:r AS TEXT)) WHERE symbol IN ('SOFT', 'BANK')"
            ),
            {"r": adr},
        )

    async def judged(sec, engine, symbols, as_of, *, boards):  # type: ignore[no-untyped-def]
        passes = [ScreenResult(s, "halal", [], {}, {"SPWO": "holds"}) for s in symbols]
        waits = ScreenResult("BANK", "doubtful", [adr])
        results = [waits if r.symbol == "BANK" else r for r in hold_back(passes, {"SOFT"})]
        return Screened(as_of, [], results, {}, {})

    monkeypatch.setattr(preview, "assess", judged)
    served = houses({"HLAL": _csv("HLAL", HELD, day="12/23/2026")})
    p = await preview.preview(Sec(), served, engine, Kept(tmp_path))  # type: ignore[arg-type]
    (soft,) = p.changes
    assert (soft.symbol, soft.before, soft.after) == ("SOFT", "doubtful", "passes, held back")
    assert soft.now.endswith("Our bots do not buy foreign companies yet.")
    assert p.held_back == (0, 1) and p.halal == (40, 40)
    assert FOREIGN_HELD_BACK not in soft.now
