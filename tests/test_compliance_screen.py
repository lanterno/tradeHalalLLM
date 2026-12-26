"""In-house AAOIFI screen: the rules, and a run end to end with a fake SEC."""

from __future__ import annotations

from datetime import date

import pytest
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncEngine

from halal_trader.compliance.aaoifi import Fundamentals, prohibited_activity, screen
from halal_trader.compliance.runner import (
    _annual,
    _newest,
    recent_quarter_instants,
    run_screen,
)
from halal_trader.compliance.sec import Company, Fact


def _f(**kw: object) -> Fundamentals:
    base: dict[str, object] = dict(
        symbol="CO",
        sic=3571,  # electronic computers
        shares_outstanding=1_000.0,
        price=100.0,  # market cap 100,000
        interest_bearing_debt=10_000.0,  # 10%
        cash_and_securities=20_000.0,  # 20%
        interest_income=100.0,
        revenue=50_000.0,  # 0.2%
    )
    base.update(kw)
    return Fundamentals(**base)  # type: ignore[arg-type]


def test_a_clean_operating_company_passes() -> None:
    r = screen(_f())
    assert r.verdict == "halal" and r.reasons == []
    assert r.metrics["debt_ratio"] == pytest.approx(0.10)


@pytest.mark.parametrize(
    ("sic", "reason"),
    [
        (6021, "banking"),
        (6311, "insurance"),
        (2085, "alcohol"),
        (2111, "tobacco"),
        (7011, "casinos"),
    ],
)
def test_prohibited_activities_fail_whatever_the_ratios(sic: int, reason: str) -> None:
    r = screen(_f(sic=sic))
    assert r.verdict == "not_halal" and reason in r.reasons[0]


def test_real_estate_is_not_excluded_by_activity() -> None:
    assert prohibited_activity(6512) is None  # operators of buildings


@pytest.mark.parametrize("sic", [6792, 6794, 6795, 6798])
def test_reits_and_royalty_owners_face_the_ratios_not_an_activity_ban(sic: int) -> None:
    assert prohibited_activity(sic) is None
    assert screen(_f(sic=sic)).verdict == "halal"


@pytest.mark.parametrize("sic", [6700, 6719, 6726, 6770, 6793, 6799])
def test_holding_companies_funds_and_shells_stay_excluded(sic: int) -> None:
    assert screen(_f(sic=sic)).verdict == "not_halal"


def test_a_mortgage_reit_fails_on_interest_income() -> None:
    """SIC 6798 also files mortgage REITs: their revenue is interest."""
    r = screen(_f(sic=6798, interest_income=45_000.0, revenue=50_000.0))
    assert r.verdict == "not_halal" and "interest income" in r.reasons[0]


def test_the_average_price_sets_market_cap_when_known() -> None:
    """A spot rally must not wash a 36%-of-average-cap debt load down below 30%."""
    spot = screen(_f(interest_bearing_debt=36_000.0, price=150.0))  # 24% of spot cap
    averaged = screen(_f(interest_bearing_debt=36_000.0, price=150.0, average_price=100.0))
    assert spot.verdict == "halal"
    assert averaged.verdict == "not_halal" and averaged.metrics["market_cap"] == 100_000.0
    assert averaged.metrics["market_cap_basis"] == 36.0


@pytest.mark.parametrize(
    ("kw", "fragment"),
    [
        ({"interest_bearing_debt": 30_000.0}, "interest-bearing debt"),  # exactly at 30%: fails
        ({"cash_and_securities": 45_000.0}, "cash and interest-bearing"),
        ({"interest_income": 2_600.0}, "interest income"),  # 5.2% of revenue
    ],
)
def test_each_ratio_limit_bites(kw: dict, fragment: str) -> None:
    r = screen(_f(**kw))
    assert r.verdict == "not_halal" and fragment in r.reasons[0]


@pytest.mark.parametrize(
    "kw", [{"price": None}, {"shares_outstanding": None}, {"revenue": None}, {"sic": None}]
)
def test_anything_not_computable_is_doubtful_not_halal(kw: dict) -> None:
    assert screen(_f(**kw)).verdict == "doubtful"  # fail closed


def test_unreported_interest_income_is_estimated_from_cash_not_taken_as_zero() -> None:
    # 20,000 of cash and securities x 5% = 1,000 of estimated interest on
    # 50,000 of revenue: 2%, under the 5% limit.
    r = screen(_f(interest_income=None))
    assert r.verdict == "halal"
    assert r.metrics["impure_income_ratio"] == pytest.approx(0.02)
    assert r.metrics["impure_income_estimated"] == 1.0
    # Cash-rich and revenue-poor: the estimate alone fails it (Microsoft and
    # Apple stopped tagging interest income; absence is not zero).
    assert screen(_f(interest_income=None, revenue=10_000.0)).verdict == "not_halal"
    # A reported figure wins over the estimate.
    assert screen(_f(interest_income=0.0)).metrics["impure_income_estimated"] == 0.0


def test_bonds_count_whatever_their_term() -> None:
    """AAOIFI 3/4/3: deposits "whether short-, medium- or long-term". Micron on
    3 December 2026, in billions: $71.4 of cash and bonds due within a year, $47.7 of
    bonds due later, against an average market value of 368.1."""
    micron = dict(cash_and_securities=71_404.0, shares_outstanding=1_131.4, price=325.33)
    assert screen(_f(**micron)).verdict == "halal"
    r = screen(_f(**micron, long_term_securities=47_729.0))
    assert r.verdict == "not_halal" and "cash and interest-bearing" in r.reasons[0]
    assert r.metrics["cash_ratio"] == pytest.approx(0.324, abs=0.001)
    # They earn interest as well: the estimate is made on all of it.
    r = screen(_f(interest_income=None, long_term_securities=5_000.0))
    assert r.metrics["impure_income_ratio"] == pytest.approx(0.025)
    # Without a cash figure the ratio cannot be told, bonds or no bonds.
    assert screen(_f(cash_and_securities=None, long_term_securities=1.0)).verdict == "doubtful"


def test_the_estimate_gives_way_to_what_was_earned_at_least() -> None:
    """Capri in the year to March 2026: $77M in interest left after the $45M it paid, on
    $3,474M of sales. The estimate on the $125M it had in September said 0.2%."""
    capri = dict(interest_income=None, cash_and_securities=125.0, revenue=3_474.0)
    r = screen(_f(**capri))
    assert r.metrics["impure_income_ratio"] == pytest.approx(0.0018, abs=1e-4)
    r = screen(_f(**capri, interest_at_least=122.0))
    assert r.metrics["impure_income_ratio"] == pytest.approx(0.0351, abs=1e-4)
    assert r.metrics["impure_income_estimated"] == 1.0  # it may have been more
    # The larger of the two stands.
    r = screen(_f(interest_income=None, interest_at_least=10.0))
    assert r.metrics["impure_income_ratio"] == pytest.approx(0.02)


def test_the_estimate_is_made_on_the_years_cash_when_that_was_more() -> None:
    """Varonis held twice as much in the year it is judged on as it does now."""
    r = screen(_f(interest_income=None, held_in_year=60_000.0))
    assert r.verdict == "not_halal" and r.metrics["impure_income_ratio"] == pytest.approx(0.06)
    r = screen(_f(interest_income=None, held_in_year=1.0))
    assert r.metrics["impure_income_ratio"] == pytest.approx(0.02)


def test_a_foreign_issuer_never_passes_without_somebody_having_read_its_report() -> None:
    result = screen(_f(foreign_filer=True))
    assert result.verdict == "doubtful"
    assert any("foreign issuer" in r for r in result.reasons)
    # Nor does it fail on such figures: a US share may be a fraction of an ordinary one, and
    # the company is then worth more than its shares times the price (tests/test_foreign.py).
    assert screen(_f(foreign_filer=True, interest_bearing_debt=40_000.0)).verdict == "doubtful"


def test_recent_quarter_instants_are_completed_quarters_newest_first() -> None:
    assert recent_quarter_instants(date(2026, 10, 1), n=3) == [
        "CY2026Q3I",
        "CY2026Q2I",
        "CY2026Q1I",
    ]
    assert recent_quarter_instants(date(2026, 2, 15), n=2) == ["CY2025Q4I", "CY2025Q3I"]


class FakeSec:
    """CIK 1 = a clean company; CIK 2 = a bank; CIK 3 = tags no debt at all."""

    async def companies(self) -> dict[str, Company]:
        return {s: Company(c, s, s) for s, c in (("SOFT", 1), ("BANK", 2), ("NODEBT", 3))}

    async def sic(self, cik: int) -> tuple[int | None, str]:
        return {
            1: (7372, "Prepackaged software"),
            2: (6021, "National banks"),
            3: (3571, "Computers"),
        }[cik]

    async def foreign_filer(self, cik: int) -> bool:
        return False

    def filed(self, accn: str) -> date | None:
        return None  # as for a filing older than the company's recent ones

    async def text(self, url: str) -> str | None:
        return None  # no fund's filing

    async def frame(self, taxonomy: str, concept: str, unit: str, period: str) -> dict[int, Fact]:
        end = date(2026, 6, 30)
        if concept == "EntityCommonStockSharesOutstanding":
            return {c: Fact(1_000.0, end, "a") for c in (1, 2, 3)}
        if concept == "LongTermDebt" and period.endswith("I"):
            return {1: Fact(5_000.0, end, "a"), 2: Fact(90_000.0, end, "a")}
        if concept == "CashAndCashEquivalentsAtCarryingValue":
            return {c: Fact(1_000.0, end, "a") for c in (1, 2, 3)}
        if concept == "Revenues" and not period.endswith("I"):
            return {c: Fact(10_000.0, date(2025, 12, 31), "a") for c in (1, 2, 3)}
        return {}


async def test_a_run_screens_and_stores_point_in_time_verdicts(engine: AsyncEngine) -> None:
    async with engine.begin() as conn:
        for sym in ("SOFT", "BANK", "NODEBT"):
            await conn.execute(
                text(
                    "INSERT INTO daily_bars (symbol, day, adjustment, open, high, low, close, "
                    "volume, fetched_at) "
                    "VALUES (:s, '2026-09-30', 'raw', 100, 100, 100, 100, 1, now())"
                ),
                {"s": sym},
            )

    results = await run_screen(
        FakeSec(), engine, ["SOFT", "BANK", "NODEBT", "ZZZZ"], date(2026, 10, 1)
    )  # type: ignore[arg-type]

    verdicts = {r.symbol: r.verdict for r in results}
    assert verdicts == {"SOFT": "halal", "BANK": "not_halal", "NODEBT": "halal", "ZZZZ": "doubtful"}
    async with engine.connect() as conn:
        rows = (
            await conn.execute(
                text(
                    "SELECT symbol, verdict, metrics->>'debt_ratio' "
                    "FROM halal_screen_results ORDER BY symbol"
                )
            )
        ).all()
    assert [r[0] for r in rows] == ["BANK", "NODEBT", "SOFT", "ZZZZ"]
    assert float({r[0]: r[2] for r in rows}["SOFT"]) == pytest.approx(0.05)


async def test_a_years_interest_is_estimated_on_that_years_balance_sheets(
    engine: AsyncEngine,
) -> None:
    async with engine.begin() as conn:
        await conn.execute(
            text(
                "INSERT INTO daily_bars (symbol, day, adjustment, open, high, low, close, "
                "volume, fetched_at) VALUES ('SOFT', '2026-12-17', 'raw', 100, 100, 100, 100, "
                "1, now())"
            )
        )

    class Spent(FakeSec):
        """$8,000 at the end of 2025, of its $10,000 of sales that year; $1,000 left."""

        async def frame(
            self, taxonomy: str, concept: str, unit: str, period: str
        ) -> dict[int, Fact]:
            if concept == "CashAndCashEquivalentsAtCarryingValue" and period == "CY2025Q4I":
                return {1: Fact(8_000.0, date(2025, 12, 31), "k")}
            return await super().frame(taxonomy, concept, unit, period)

    (r,) = await run_screen(Spent(), engine, ["SOFT"], date(2026, 12, 18))  # type: ignore[arg-type]
    assert r.metrics["impure_income_ratio"] == pytest.approx(0.04)  # 5% of 8,000, not of 1,000


async def test_a_run_uses_the_36_month_average_when_there_is_a_year_of_history(
    engine: AsyncEngine,
) -> None:
    async with engine.begin() as conn:
        await conn.execute(
            text(
                "INSERT INTO daily_bars (symbol, day, adjustment, open, high, low, close, "
                "volume, fetched_at) VALUES ('SOFT', '2026-09-30', :a, 100, 100, 100, 100, "
                "1, now())"
            ),
            [{"a": "raw"}, {"a": "all"}],  # nothing adjusted after the screen date
        )
        # Month-end adjusted closes of 50 for 14 months (plus a mid-month bar
        # that is not a month end and must not count).
        for m in range(14):
            y, mo = divmod(8 - m, 12)
            await conn.execute(
                text(
                    "INSERT INTO daily_bars (symbol, day, adjustment, open, high, low, close, "
                    "volume, fetched_at) VALUES ('SOFT', :d, 'all', 50, 50, 50, 50, 1, now())"
                ),
                {"d": date(2026 + y, mo + 1, 28)},
            )
        await conn.execute(
            text(
                "INSERT INTO daily_bars (symbol, day, adjustment, open, high, low, close, "
                "volume, fetched_at) VALUES ('SOFT', '2026-09-10', 'all', 999, 999, 999, 999, "
                "1, now())"
            )
        )

    (r,) = await run_screen(FakeSec(), engine, ["SOFT"], date(2026, 10, 1))  # type: ignore[arg-type]

    # September's month end is the 09-30 close of 100; 13 earlier month ends of 50.
    assert r.metrics["market_cap"] == pytest.approx(1_000 * (13 * 50 + 100) / 14)


async def test_a_split_after_the_screen_date_does_not_shrink_the_average(
    engine: AsyncEngine,
) -> None:
    # A 4:1 split after 2019-06-30: adjusted closes are a quarter of the raw
    # ones, while the share count filed then is the pre-split one.
    async with engine.begin() as conn:
        rows = [("2019-06-28", "raw", 100.0), ("2019-06-28", "all", 25.0)]
        rows += [
            (date(2019 - (m > 5), (5 - m) % 12 + 1, 27).isoformat(), "all", 25.0) for m in range(14)
        ]
        await conn.execute(
            text(
                "INSERT INTO daily_bars (symbol, day, adjustment, open, high, low, close, "
                "volume, fetched_at) VALUES ('SOFT', :d, :a, :c, :c, :c, :c, 1, now()) "
                "ON CONFLICT DO NOTHING"
            ),
            [{"d": date.fromisoformat(d), "a": a, "c": c} for d, a, c in rows],
        )

    (r,) = await run_screen(FakeSec(), engine, ["SOFT"], date(2019, 6, 30))  # type: ignore[arg-type]

    assert r.metrics["market_cap"] == pytest.approx(100_000.0)  # 1,000 pre-split shares x 100


class FilerShapes(FakeSec):
    """Real filing shapes that v2 misread.

    CIK 10 (like CVX): debt only as LongTermDebtAndCapitalLeaseObligations-
    IncludingCurrentMaturities, cash only including restricted cash.
    CIK 11 (like XOM): noncurrent debt with leases + DebtCurrent.
    CIK 12 (like GOOG): no dei shares (multi-class), diluted shares only;
    revenue under the Including-assessed-tax concept.
    """

    async def companies(self) -> dict[str, Company]:
        return {s: Company(c, s, s) for s, c in (("OIL", 10), ("OIL2", 11), ("MULTI", 12))}

    async def sic(self, cik: int) -> tuple[int | None, str]:
        return (2911, "Petroleum refining") if cik in (10, 11) else (7370, "Services")

    async def frame(self, taxonomy: str, concept: str, unit: str, period: str) -> dict[int, Fact]:
        end = date(2026, 6, 30)
        instant = period.endswith("I")
        table: dict[str, dict[int, float]] = {
            "EntityCommonStockSharesOutstanding": {10: 1_000.0, 11: 1_000.0} if instant else {},
            "WeightedAverageNumberOfDilutedSharesOutstanding": ({} if instant else {12: 2_000.0}),
            "LongTermDebtAndCapitalLeaseObligationsIncludingCurrentMaturities": (
                {10: 37_000.0} if instant else {}
            ),
            "LongTermDebtAndCapitalLeaseObligations": {11: 33_000.0} if instant else {},
            "DebtCurrent": {11: 14_000.0} if instant else {},
            "ShortTermBorrowings": {10: 400.0} if instant else {},
            "CashAndCashEquivalentsAtCarryingValue": {11: 1_000.0, 12: 1_000.0} if instant else {},
            "CashCashEquivalentsRestrictedCashAndRestrictedCashEquivalents": (
                {10: 2_000.0} if instant else {}
            ),
            "Revenues": {10: 50_000.0, 11: 50_000.0} if not instant else {},
            "RevenueFromContractWithCustomerIncludingAssessedTax": (
                {12: 50_000.0} if not instant else {}
            ),
        }
        return {c: Fact(v, end, "a") for c, v in table.get(concept, {}).items()}


async def test_v3_reads_every_debt_family_and_falls_back_for_shares_cash_revenue(
    engine: AsyncEngine,
) -> None:
    async with engine.begin() as conn:
        for sym in ("OIL", "OIL2", "MULTI"):
            await conn.execute(
                text(
                    "INSERT INTO daily_bars (symbol, day, adjustment, open, high, low, close, "
                    "volume, fetched_at) VALUES (:s, '2026-09-30', 'raw', 100, 100, 100, 100, "
                    "1, now())"
                ),
                {"s": sym},
            )

    results = await run_screen(FilerShapes(), engine, ["OIL", "OIL2", "MULTI"], date(2026, 10, 1))  # type: ignore[arg-type]
    by = {r.symbol: r for r in results}

    # 37,000 + 400 of debt on a 100,000 market cap: 37.4%, not v2's 0.4%.
    assert by["OIL"].metrics["debt_ratio"] == pytest.approx(0.374)
    assert by["OIL"].verdict == "not_halal"
    assert by["OIL"].metrics["cash_ratio"] == pytest.approx(0.02)  # restricted-inclusive cash
    assert by["OIL2"].metrics["debt_ratio"] == pytest.approx(0.47)  # 33,000 + 14,000
    # 2,000 diluted shares x 100 = 200,000 market cap; revenue found.
    assert by["MULTI"].metrics["market_cap"] == pytest.approx(200_000.0)
    assert by["MULTI"].verdict == "halal"


async def test_the_sec_client_memoises_frames_and_sic_codes() -> None:
    import httpx

    from halal_trader.compliance.sec import SecClient

    urls: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        urls.append(str(request.url))
        if "frames" in str(request.url):
            if "Missing" in str(request.url):
                return httpx.Response(404)
            row = {"cik": 1, "val": 5.0, "end": "2026-06-30", "accn": "a"}
            return httpx.Response(200, json={"data": [row]})
        forms = ["20-F", "6-K"] if "CIK0000000002" in str(request.url) else ["10-K", "20-F"]
        return httpx.Response(
            200,
            json={
                "sic": "3571",
                "sicDescription": "Computers",
                "filings": {"recent": {"form": forms}},
            },
        )

    sec = SecClient(
        "test test@example.invalid",
        client=httpx.AsyncClient(transport=httpx.MockTransport(handler)),
        min_interval_s=0.0,
    )
    for _ in range(3):
        assert (await sec.frame("us-gaap", "LongTermDebt", "USD", "CY2026Q2I"))[1].val == 5.0
        assert await sec.frame("us-gaap", "Missing", "USD", "CY2026Q2I") == {}
        assert await sec.sic(1) == (3571, "Computers")

    assert len(urls) == 3  # one per distinct request, however often asked
    # The submissions record already read for the SIC code says who files 20-F only.
    assert await sec.foreign_filer(1) is False  # a 10-K filer, whatever else it filed
    assert await sec.foreign_filer(2) is True
    assert len(urls) == 4


def test_quarter_ends_within_the_window() -> None:
    from halal_trader.compliance.history import quarter_ends

    assert quarter_ends(date(2025, 5, 1), date(2026, 3, 31)) == [
        date(2025, 6, 30),
        date(2025, 9, 30),
        date(2025, 12, 31),
        date(2026, 3, 31),
    ]


async def test_screen_history_screens_each_quarters_universe_once(engine: AsyncEngine) -> None:
    from halal_trader.compliance.history import screen_history

    async with engine.begin() as conn:
        for sym in ("SOFT", "BANK"):
            await conn.execute(
                text(
                    "INSERT INTO monthly_bars (symbol, month, close, volume, vwap) "
                    "SELECT :s, m::date, 100, 1e6, 100 FROM generate_series("
                    "'2025-01-01'::date, '2026-06-01'::date, '1 month') AS m"
                ),
                {"s": sym},
            )
            await conn.execute(
                text(
                    "INSERT INTO daily_bars (symbol, day, adjustment, open, high, low, close, "
                    "volume, fetched_at) VALUES (:s, :d, 'raw', 100, 100, 100, 100, 1, now())"
                ),
                [{"s": sym, "d": d} for d in (date(2025, 12, 30), date(2026, 3, 30))],
            )

    first = await screen_history(
        FakeSec(), engine, start=date(2025, 12, 1), end=date(2026, 3, 31), top_n=10
    )  # type: ignore[arg-type]
    again = await screen_history(
        FakeSec(), engine, start=date(2025, 12, 1), end=date(2026, 3, 31), top_n=10
    )  # type: ignore[arg-type]

    assert first == {date(2025, 12, 31): 1, date(2026, 3, 31): 1}  # SOFT halal, BANK not
    assert again == {}


async def test_rescreen_redoes_rows_from_an_older_method_once(
    engine: AsyncEngine,
) -> None:
    from halal_trader.compliance.history import rescreen_stale

    class Foreign(FakeSec):
        async def foreign_filer(self, cik: int) -> bool:
            return cik == 3

    async with engine.begin() as conn:
        await conn.execute(
            text(
                "INSERT INTO daily_bars (symbol, day, adjustment, open, high, low, close, "
                "volume, fetched_at) VALUES (:s, '2026-06-30', 'raw', 100, 100, 100, 100, 1, now())"
            ),
            [{"s": s} for s in ("SOFT", "NODEBT")],
        )
    as_of, newest = date(2026, 7, 1), date(2026, 7, 8)
    for day in (as_of, newest):
        await run_screen(FakeSec(), engine, ["SOFT", "NODEBT"], day)  # type: ignore[arg-type]
    async with engine.begin() as conn:  # as if screened by an older method
        await conn.execute(text("UPDATE halal_screen_results SET method = 'aaoifi-sec-v3'"))

    # The newest is the evening run's to make again, on the funds' lists of the day.
    assert await rescreen_stale(Foreign(), engine) == {as_of: 2}  # type: ignore[arg-type]
    assert await rescreen_stale(Foreign(), engine) == {}  # type: ignore[arg-type]  # resumable
    async with engine.connect() as conn:
        rows = await conn.execute(
            text("SELECT symbol, verdict FROM halal_screen_current WHERE as_of = :d"), {"d": as_of}
        )
        verdicts = {r.symbol: r.verdict for r in rows}
        kept = (
            await conn.execute(
                text("SELECT count(*) FROM halal_screen_results WHERE method = 'aaoifi-sec-v3'")
            )
        ).scalar()
    assert verdicts == {"SOFT": "halal", "NODEBT": "doubtful"}
    assert kept == 4  # the older method's verdicts are still there, unchanged


async def test_a_rescreen_goes_forward_in_time(
    engine: AsyncEngine, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Each date reads what the funds had refused before it: backwards, September's refusal
    # was written down after December had been judged without it.
    from halal_trader.compliance import history

    days = [date(2026, 9, 30), date(2026, 6, 30), date(2026, 12, 18), date(2026, 3, 31)]
    async with engine.begin() as conn:
        await conn.execute(
            text(
                "INSERT INTO halal_screen_results (as_of, symbol, sic_description, verdict, "
                "reasons, metrics, method, screened_at) VALUES (:a, 'SOFT', '', 'halal', '[]', "
                "'{}', 'aaoifi-sec-v15', now())"
            ),
            [{"a": d} for d in days],
        )
    seen: list[date] = []

    async def screened(sec: object, engine: object, symbols: object, as_of: date) -> list[object]:
        seen.append(as_of)
        return []

    monkeypatch.setattr(history, "run_screen", screened)
    await history.rescreen_stale(FakeSec(), engine)  # type: ignore[arg-type]
    assert seen == sorted(days)[:-1]


def test_a_mis_scaled_share_count_gives_way_to_the_smaller() -> None:
    from halal_trader.compliance.runner import share_count

    assert share_count(185_534_704_000_000.0, 185_900_000.0) == 185_900_000.0  # Alcoa 2019
    assert share_count(1_000.0, 1_100.0) == 1_000.0  # ordinary dilution: the cover page
    assert share_count(None, 1_100.0) == 1_100.0
    assert share_count(1_000.0, None) == 1_000.0
    assert share_count(None, None) is None


async def test_a_fiscal_year_that_ended_this_summer_is_read_once_its_report_is_in() -> None:
    """Micron's year ends in early September; its sales had tripled while the screen
    still divided its interest by last year's."""
    ended = date(2026, 9, 3)
    asked: list[str] = []

    class Sec:
        def __init__(self, filed: date | None) -> None:
            self.on = filed

        def filed(self, accn: str) -> date | None:
            return self.on if accn == "c" else None

        async def frame(self, taxonomy: str, concept: str, unit: str, period: str):  # type: ignore[no-untyped-def]
            asked.append(period)
            return {
                "CY2026": {1: Fact(133.0, ended, "c")},
                "CY2025": {1: Fact(37.0, date(2025, 8, 28), "b"), 2: Fact(5.0, ended, "b")},
            }.get(period, {})

    async def revenue(as_of: date, filed: date | None = None) -> float | None:
        return _newest(await _annual(Sec(filed), "Revenues", as_of), 1)  # type: ignore[arg-type]

    # The day it was filed is known: it counts from then on.
    assert await revenue(date(2026, 10, 8), filed=date(2026, 10, 9)) == 37.0
    assert await revenue(date(2026, 10, 9), filed=date(2026, 10, 9)) == 133.0
    # Not known (a screen of a day long past): from the day it was due.
    assert await revenue(date(2026, 12, 1)) == 37.0  # 89 days on
    assert await revenue(date(2026, 12, 2)) == 133.0
    assert asked[:3] == ["CY2026", "CY2025", "CY2024"]
