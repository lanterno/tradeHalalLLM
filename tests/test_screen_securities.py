"""What the screen reads as a company's shares: their count, their price, and what they are."""

from __future__ import annotations

from datetime import date, timedelta

import pytest
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncEngine

from halal_trader.compliance import businesses_read
from halal_trader.compliance.runner import StalePrices, run_screen, share_count
from halal_trader.compliance.securities import kind_of
from tests.test_compliance_screen import FakeSec

AS_OF = date(2026, 12, 18)


@pytest.mark.parametrize(
    ("name", "kind"),
    [
        ("Alphabet Inc. Class A Common Stock", "common"),
        ("Federal Realty Investment Trust", "common"),
        ("Bright Horizons Family Solutions Inc.", "common"),
        ("Adsense Holdings Common Stock", "common"),
        (None, "common"),
        ("GraniteShares ETF Trust GraniteShares 2x Long AMD Daily ETF", "fund"),
        ("ProShares UltraPro QQQ", "fund"),
        ("First Trust NASDAQ-100-Technology Sector Index Fund", "fund"),
        ("iShares Trust iShares Preferred and Income Securities ETF", "fund"),
        ("BeOne Medicines Ltd. American Depositary Shares", "depositary"),
        ("Baidu, Inc. ADS", "depositary"),
        ("KANZHUN LIMITED American Depository Shares", "depositary"),
        (
            "Alphabet Inc. Depositary Shares representing a 1/20th Interest in a Share of "
            "Series A Mandatory Convertible Preferred Stock",
            "preferred",
        ),
    ],
)
def test_the_listed_name_says_what_kind_of_security_it_is(name: str | None, kind: str) -> None:
    assert kind_of(name) == kind


def test_a_statement_in_millions_gives_way_to_the_cover_page() -> None:
    # McDonald's: 708.3 (millions, unscaled) against 705.8 million on the cover page.
    assert share_count(705_784_744.0, 708.3, price=282.0, balance=40e9) == 705_784_744.0
    assert share_count(270_570_179.0, 294_602.0, price=60.0, balance=1.3e9) == 270_570_179.0


def test_the_smaller_count_still_wins_when_a_company_could_be_that_small() -> None:
    # Alcoa's cover page once said 185 trillion shares: the smaller count is the real one.
    assert share_count(185_534_704_000_000.0, 185_900_000.0, price=40.0, balance=2e9) == (
        185_900_000.0
    )
    # Two share classes: the cover page counts one of them, and the strict reading stays.
    assert share_count(252_403_844.0, 824_000_000.0, price=15.5, balance=2.4e9) == 252_403_844.0
    # Neither count gives a value a company can have: the larger is no better.
    assert share_count(185_534_704_000_000.0, 185.9, price=40.0, balance=2e9) == 185.9
    # Without a price or a balance sheet there is nothing to tell them apart by.
    assert share_count(705_784_744.0, 708.3) == 708.3


async def _bars(engine: AsyncEngine, *last: tuple[str, date]) -> None:
    async with engine.begin() as conn:
        await conn.execute(
            text(
                "INSERT INTO daily_bars (symbol, day, adjustment, open, high, low, close, "
                "volume, fetched_at) VALUES (:s, :d, 'raw', 100, 100, 100, 100, 1, now())"
            ),
            [{"s": s, "d": d} for s, d in last],
        )


async def _run(engine: AsyncEngine, name: str, *, last: str = "2026-12-18") -> tuple[str, str]:
    await _bars(engine, ("SOFT", date.fromisoformat(last)), ("SPY", AS_OF))
    async with engine.begin() as conn:
        await conn.execute(
            text(
                "INSERT INTO market_assets (symbol, name, exchange, tradable, fractionable, "
                "status, synced_at) VALUES ('SOFT', :n, 'NYSE', true, true, 'active', now())"
            ),
            {"n": name},
        )
    (r,) = await run_screen(FakeSec(), engine, ["SOFT"], AS_OF)  # type: ignore[arg-type]
    return r.verdict, r.reasons[0] if r.reasons else ""


@pytest.fixture
def read(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(businesses_read.READ, 1, "Soft Inc.")


async def test_common_stock_priced_this_week_passes(engine: AsyncEngine, read: None) -> None:
    assert await _run(engine, "Soft Inc. Common Stock", last="2026-12-08") == ("halal", "")


@pytest.mark.parametrize(
    ("name", "last", "why"),
    [
        ("Soft Inc. American Depositary Shares", "2026-12-18", "ADR ratio unknown"),
        ("Soft Inc. Series B Preferred Stock", "2026-12-18", "a preferred share"),
        ("Soft Software ETF", "2026-12-18", "a fund, not a company"),
        ("Soft Inc. Common Stock", "2026-12-07", "last traded on 2026-12-07"),
    ],
)
async def test_what_is_not_a_companys_traded_common_stock_is_doubtful(
    engine: AsyncEngine, read: None, name: str, last: str, why: str
) -> None:
    verdict, reason = await _run(engine, name, last=last)
    assert verdict == "doubtful" and why in reason


async def test_prices_that_stopped_for_everybody_say_nothing_of_one_company(
    engine: AsyncEngine, read: None
) -> None:
    # Alpaca unreachable for eleven days: every stock failed for want of a price, the screen was
    # stored as the newest, and the core sold all it held.
    stopped = AS_OF - timedelta(days=11)
    await _bars(engine, ("SOFT", stopped), ("SPY", stopped))
    (r,) = await run_screen(FakeSec(), engine, ["SOFT"], AS_OF)  # type: ignore[arg-type]
    assert r.verdict == "halal"


async def test_a_price_update_that_failed_for_many_stops_the_screen(engine: AsyncEngine) -> None:
    stuck = [f"S{chr(65 + i)}" for i in range(12)]
    stopped = AS_OF - timedelta(days=11)
    await _bars(engine, *((s, stopped) for s in stuck[:11]), ("SPY", AS_OF))
    with pytest.raises(StalePrices, match="11 companies all stop on 2026-12-07"):
        await run_screen(FakeSec(), engine, stuck, AS_OF)  # type: ignore[arg-type]
    async with engine.connect() as conn:
        stored = (await conn.execute(text("SELECT count(*) FROM halal_screen_results"))).scalar()
    assert stored == 0  # the last screen stands


async def test_companies_that_stopped_each_on_a_day_of_its_own_are_only_doubted(
    engine: AsyncEngine,
) -> None:
    gone = [f"S{chr(65 + i)}" for i in range(12)]
    days = (AS_OF - timedelta(days=11 + n) for n in range(12))
    await _bars(engine, *zip(gone, days, strict=True), ("SPY", AS_OF))
    results = await run_screen(FakeSec(), engine, gone, AS_OF)  # type: ignore[arg-type]
    assert all("last traded on" in r.reasons[0] for r in results) and len(results) == 12
