"""The point-in-time liquidity universe (data/universe.py)."""

from __future__ import annotations

from datetime import date

from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncEngine

from halal_trader.data.alpaca_market import Asset
from halal_trader.data.universe import month_starts, stock_symbols, universe_at


def _asset(symbol: str, exchange: str = "NYSE", status: str = "active") -> Asset:
    return Asset(symbol, "", exchange, True, False, status)


def test_only_plain_exchange_tickers_are_stocks() -> None:
    assets = [
        _asset("AAPL", "NASDAQ"),
        _asset("SIVB", "NASDAQ", "inactive"),  # delisted: kept
        _asset("BRK.B"),
        _asset("ALZH_DELISTED", "NASDAQ", "inactive"),
        _asset("PBTDF", "OTC"),
        _asset("SPY", "ARCA"),
    ]
    assert stock_symbols(assets) == ["AAPL", "SIVB"]


def test_month_starts_cross_a_year() -> None:
    assert month_starts(date(2025, 11, 20), date(2026, 2, 1)) == [
        date(2025, 11, 1),
        date(2025, 12, 1),
        date(2026, 1, 1),
        date(2026, 2, 1),
    ]


async def _months(
    engine: AsyncEngine, symbol: str, months: list[date], close: float, vol: float
) -> None:
    async with engine.begin() as conn:
        await conn.execute(
            text(
                "INSERT INTO monthly_bars (symbol, month, close, volume, vwap) "
                "VALUES (:s, :m, :c, :v, :c)"
            ),
            [{"s": symbol, "m": m, "c": close, "v": vol} for m in months],
        )


async def test_the_universe_knows_only_the_trailing_twelve_months(engine: AsyncEngine) -> None:
    year = month_starts(date(2025, 3, 1), date(2026, 2, 1))  # the 12 months before 2026-03
    await _months(engine, "BIG", year, 100.0, 1e6)  # 1e8 a month
    await _months(engine, "MID", year, 50.0, 1e6)  # 5e7
    await _months(engine, "DEAD", year[:8], 80.0, 1e6)  # delisted after 8 months: still counts
    await _months(engine, "PENNY", year, 2.0, 1e9)  # huge volume, under $5
    await _months(engine, "NEW", year[-3:], 100.0, 1e9)  # only 3 months of history
    await _months(engine, "LATER", [date(2026, 3, 1)], 100.0, 1e12)  # the as-of month: unknown

    assert await universe_at(engine, date(2026, 3, 15), top_n=10) == ["BIG", "DEAD", "MID"]
    assert await universe_at(engine, date(2026, 3, 15), top_n=1) == ["BIG"]


async def test_equal_dollar_volumes_rank_by_symbol(engine: AsyncEngine) -> None:
    year = month_starts(date(2025, 3, 1), date(2026, 2, 1))
    for symbol in ("ZED", "ALF", "MID"):  # three clones: one dollar volume
        await _months(engine, symbol, year, 100.0, 1e6)

    for _ in range(3):
        assert await universe_at(engine, date(2026, 3, 15), top_n=10) == ["ALF", "MID", "ZED"]
    assert await universe_at(engine, date(2026, 3, 15), top_n=2) == ["ALF", "MID"]


async def test_identical_histories_rank_the_same_way_on_every_read(engine: AsyncEngine) -> None:
    """A rename stored under both tickers has byte-identical bars; float sums taken in
    different orders could tell them apart, exact decimals cannot."""
    year = month_starts(date(2025, 3, 1), date(2026, 2, 1))
    awkward = [0.1, 0.2, 0.3, 1e8 + 0.7, 3.3, 1e-3, 7.77, 2e7 / 3, 0.01, 9.9, 4.4, 1e6 + 0.1]
    for symbol in ("NEW", "OLD"):  # same bars, inserted in opposite month orders
        months = list(zip(year, awkward))
        if symbol == "OLD":
            months.reverse()
        async with engine.begin() as conn:
            await conn.execute(
                text(
                    "INSERT INTO monthly_bars (symbol, month, close, volume, vwap) "
                    "VALUES (:s, :m, 50.0, :v, 50.0)"
                ),
                [{"s": symbol, "m": m, "v": v} for m, v in months],
            )

    for _ in range(5):
        assert await universe_at(engine, date(2026, 3, 15), top_n=2) == ["NEW", "OLD"]


async def test_pit_schedule_joins_that_months_universe_with_the_last_screen_before_it(
    engine: AsyncEngine,
) -> None:
    from halal_trader.research.pit import UNMAPPED, pit_schedule

    year = month_starts(date(2025, 1, 1), date(2026, 3, 1))
    for sym in ("A", "B", "GONE"):
        await _months(engine, sym, year, 100.0, 1e6)
    async with engine.begin() as conn:
        rows = [
            # 2025-12-31: A halal, B not, GONE unmapped.
            ("2025-12-31", "A", "halal", ""),
            ("2025-12-31", "B", "not_halal", ""),
            ("2025-12-31", "GONE", "doubtful", UNMAPPED),
            # 2026-03-31: B becomes halal -- after the months asked for below.
            ("2026-03-31", "A", "halal", ""),
            ("2026-03-31", "B", "halal", ""),
        ]
        await conn.execute(
            text(
                "INSERT INTO halal_screen_results (as_of, symbol, sic_description, verdict, "
                "reasons, metrics, method, screened_at) VALUES (:a, :s, :d, :v, "
                "'[]', '{}', 'test', now())"
            ),
            [{"a": date.fromisoformat(a), "s": s, "v": v, "d": d} for a, s, v, d in rows],
        )

    sched = await pit_schedule(engine, start=date(2025, 12, 1), end=date(2026, 3, 1), top_n=10)

    assert sched.eligible_from[date(2025, 12, 1)] == set()  # no screen yet
    assert sched.eligible_from[date(2026, 1, 1)] == {"A"}
    assert sched.eligible_from[date(2026, 3, 1)] == {"A"}  # the March 31 screen is in the future
    assert sched.universe == {"A", "B", "GONE"}
    assert sched.unmapped == {2026: 1 / 3}


async def test_the_unmapped_share_counts_companies_not_funds(engine: AsyncEngine) -> None:
    from halal_trader.compliance.delisted import Match, store_matches
    from halal_trader.research.pit import UNMAPPED, pit_schedule

    year = month_starts(date(2025, 1, 1), date(2026, 2, 1))
    for sym in ("A", "ETF", "GONE"):
        await _months(engine, sym, year, 100.0, 1e6)
    async with engine.begin() as conn:
        await conn.execute(
            text(
                "INSERT INTO halal_screen_results (as_of, symbol, sic_description, verdict, "
                "reasons, metrics, method, screened_at) VALUES ('2025-12-31', :s, :d, :v, "
                "'[]', '{}', 'test', now())"
            ),
            [
                {"s": "A", "v": "halal", "d": ""},
                {"s": "ETF", "v": "doubtful", "d": UNMAPPED},
                {"s": "GONE", "v": "doubtful", "d": UNMAPPED},
            ],
        )
    await store_matches(engine, [Match("ETF", "fund", asset_name="Some ETF")])

    sched = await pit_schedule(engine, start=date(2026, 1, 1), end=date(2026, 2, 1), top_n=10)

    assert sched.unmapped == {2026: 1 / 2}  # GONE of {A, GONE}; the fund is no company


async def test_an_eligible_firm_carries_what_its_screen_recorded(engine: AsyncEngine) -> None:
    from halal_trader.research.pit import Firm, pit_schedule

    year = month_starts(date(2025, 1, 1), date(2026, 2, 1))
    for sym in ("A", "B", "C", "D"):
        await _months(engine, sym, year, 100.0, 1e6)
    async with engine.begin() as conn:
        await conn.execute(
            text(
                "INSERT INTO halal_screen_results (as_of, symbol, cik, sic_description, verdict, "
                "reasons, metrics, method, screened_at) VALUES ('2025-12-31', :s, :k, :d, "
                ":v, '[]', CAST(:m AS JSONB), 'test', now())"
            ),
            [
                {
                    "s": "A",
                    "k": 7,
                    "d": "SEMIS",
                    "v": "halal",
                    "m": '{"price": 12.5, "shares_outstanding": 4e6}',
                },
                {
                    "s": "B",
                    "k": 8,
                    "d": "SOFT",
                    "v": "halal",
                    "m": '{"price": 3.0, "shares_outstanding": null}',
                },
                {"s": "C", "k": None, "d": "", "v": "halal", "m": "{}"},
                {"s": "D", "k": 9, "d": "BANK", "v": "not_halal", "m": '{"price": 1.0}'},
            ],
        )

    sched = await pit_schedule(engine, start=date(2026, 1, 1), end=date(2026, 1, 1), top_n=10)

    screened = date(2025, 12, 31)
    assert sched.firms_from[date(2026, 1, 1)] == {
        "A": Firm(7, 12.5 * 4e6, screened, "SEMIS"),
        "B": Firm(8, None, screened, "SOFT"),  # no share count: no cap
        "C": Firm(None, None, screened, ""),
    }


async def _ending(engine: AsyncEngine, counts: dict[date, int]) -> None:
    async with engine.begin() as conn:
        await conn.execute(
            text(
                "INSERT INTO monthly_bars (symbol, month, close, volume, vwap) "
                "VALUES (:s, :m, 10, 1000, 10)"
            ),
            [
                {"s": f"{chr(65 + k)}{chr(65 + i // 26)}{chr(65 + i % 26)}", "m": m}
                for k, (m, n) in enumerate(counts.items())
                for i in range(n)
            ],
        )


# The last bars of the stored names on 26 December 2026, a tenth of the full months.
ENDED = {
    date(2021, 2, 1): 9,
    date(2021, 5, 1): 11,
    date(2021, 8, 1): 10,
    date(2021, 11, 1): 14,
    date(2022, 2, 1): 8,
    date(2022, 6, 1): 8,
    date(2022, 9, 1): 9,
    date(2022, 12, 1): 1,
    date(2023, 9, 1): 1,
    date(2026, 1, 1): 1,
    date(2026, 9, 1): 1,
    date(2026, 10, 1): 19,  # units and rights that have not traded lately, for the most part
    date(2026, 11, 1): 54,
    date(2026, 12, 1): 200,
}


async def test_the_stretch_whose_delisted_names_are_missing_is_named_to_its_end(
    engine: AsyncEngine,
) -> None:
    """The stored names lack the companies taken over since the autumn of 2022: no share of
    what is stored can show it, and the count of names that end each quarter does."""
    from halal_trader.research.pit import pit_schedule

    await _ending(engine, ENDED)
    sched = await pit_schedule(engine, start=date(2023, 1, 1), end=date(2023, 2, 1), top_n=10)
    assert max(sched.endings) == date(2026, 7, 1)
    assert sched.endings[date(2022, 7, 1)] == 9 and sched.endings[date(2025, 4, 1)] == 0
    assert sched.missing_delistings == [(date(2022, 10, 1), date(2026, 7, 1))]
    assert "2021 44  2022 26  2023 1  2024 0  2025 0  2026 2 (to September 2026)" in sched.bias
    assert (
        "From October 2022 to September 2026 takeovers and failures are left out of the test"
        in sched.bias
    )
    assert sched.bias.endswith("; later months cannot be judged yet.")


async def test_a_new_year_s_first_bars_do_not_hide_the_year_before(engine: AsyncEngine) -> None:
    """Once a January bar is stored, 2026 is no longer the newest year: the names that merely
    have no recent bar must not make it look sound."""
    from halal_trader.research.pit import endings, thin_stretches

    hole = (date(2022, 10, 1), date(2026, 7, 1))
    await _ending(engine, ENDED | {date(2027, 1, 1): 500})
    counted = await endings(engine)
    assert max(counted) == date(2026, 7, 1) and thin_stretches(counted) == [hole]
    await _months(engine, "ZZZZ", [date(2027, 3, 1)], 100.0, 1e6)
    counted = await endings(engine)  # the last quarter is counted now, and the hole stays named
    assert counted[date(2026, 10, 1)] == 273 and thin_stretches(counted) == [hole]


async def test_years_stored_before_any_name_ends_are_a_hole_too(engine: AsyncEngine) -> None:
    from halal_trader.research.pit import endings, thin_stretches

    await _ending(engine, ENDED)
    await _months(engine, "LIVE", month_starts(date(2020, 1, 1), date(2026, 12, 1)), 100.0, 1e6)
    assert thin_stretches(await endings(engine)) == [
        (date(2020, 1, 1), date(2020, 10, 1)),
        (date(2022, 10, 1), date(2026, 7, 1)),
    ]


async def test_nothing_stored_has_no_endings(engine: AsyncEngine) -> None:
    from halal_trader.research.pit import endings, thin_stretches

    assert await endings(engine) == {} and thin_stretches({}) == []
