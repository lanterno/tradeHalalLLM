"""The numbers investors read off a company's filings, for the stock page."""

from __future__ import annotations

import json
from datetime import UTC, date, datetime, timedelta

import pytest
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncEngine

from halal_trader.portfolio import stock_numbers


def _flow(start: str, end: str, val: float, filed: str = "2026-11-01") -> dict:
    return {"start": start, "end": end, "val": val, "filed": filed}


def _instant(end: str, val: float, filed: str = "2026-11-01") -> dict:
    return {"end": end, "val": val, "filed": filed}


# A calendar-year company, three quarters into 2026.
REVENUE = [
    _flow("2024-01-01", "2024-12-31", 80.0),
    _flow("2024-01-01", "2024-09-30", 55.0),
    _flow("2025-01-01", "2025-12-31", 100.0),
    _flow("2025-01-01", "2025-09-30", 70.0),
    _flow("2026-01-01", "2026-09-30", 90.0),
    _flow("2026-07-01", "2026-09-30", 31.0),  # a quarter alone: not a year-to-date
]


def _facts(**concepts: list[dict]) -> dict:
    return {name: {"units": {"USD": items}} for name, items in concepts.items()}


def test_twelve_months_are_the_last_year_plus_this_years_to_date_minus_last_years() -> None:
    assert stock_numbers.ttm(REVENUE) == (100.0 + 90.0 - 70.0, date(2026, 9, 30))


def test_a_company_with_only_annual_figures_reads_its_last_year() -> None:
    assert stock_numbers.ttm(REVENUE[:3]) == (100.0, date(2025, 12, 31))


def test_a_later_filing_corrects_an_earlier_one() -> None:
    restated = [*REVENUE, _flow("2025-01-01", "2025-12-31", 104.0, filed="2026-12-01")]
    value, _ = stock_numbers.ttm(restated)  # type: ignore[misc]
    assert value == pytest.approx(104.0 + 90.0 - 70.0)


def test_no_annual_figure_means_no_twelve_months() -> None:
    assert stock_numbers.ttm([_flow("2026-01-01", "2026-09-30", 90.0)]) is None


def test_compute_takes_the_first_concept_a_company_uses_and_a_years_growth() -> None:
    raw = stock_numbers.compute(
        _facts(
            Revenues=REVENUE,
            NetIncomeLoss=[_flow("2025-01-01", "2025-12-31", 10.0)],
            StockholdersEquity=[_instant("2025-12-31", 40.0), _instant("2026-09-30", 50.0)],
        )
    )
    assert raw["revenue"] == pytest.approx(120.0)
    # the twelve months to 2025-09-30: 80 + 70 - 55
    assert raw["revenue_prior"] == pytest.approx(95.0)
    assert raw["net_income"] == 10.0 and raw["equity"] == 50.0
    assert raw["period_end"] == "2026-09-30" and raw["filed"] == "2026-11-01"
    assert "gross_profit" not in raw  # missing, never estimated


def test_ratios_at_a_price() -> None:
    raw = {
        "revenue": 200.0,
        "revenue_prior": 160.0,
        "gross_profit": 120.0,
        "operating_income": 40.0,
        "net_income": 20.0,
        "operating_cash_flow": 30.0,
        "capex": 10.0,
        "equity": 100.0,
        "current_assets": 60.0,
        "current_liabilities": 30.0,
    }
    r = stock_numbers.ratios(raw, price=10.0, shares=40.0, debt=25.0)
    assert r["market_cap"] == 400.0
    assert r["pe"] == pytest.approx(20.0) and r["ps"] == pytest.approx(2.0)
    assert r["pb"] == pytest.approx(4.0) and r["fcf_yield"] == pytest.approx(0.05)
    assert r["roe"] == pytest.approx(0.2) and r["gross_margin"] == pytest.approx(0.6)
    assert r["revenue_growth"] == pytest.approx(0.25)
    assert r["debt_to_equity"] == pytest.approx(0.25) and r["current_ratio"] == pytest.approx(2.0)


def test_a_loss_has_no_price_to_earnings_and_negative_equity_no_book_ratios() -> None:
    r = stock_numbers.ratios(
        {"net_income": -5.0, "equity": -10.0, "revenue": 50.0}, price=1.0, shares=100.0, debt=5.0
    )
    assert r["pe"] is None and r["pb"] is None and r["roe"] is None
    assert r["debt_to_equity"] is None
    assert r["net_margin"] == pytest.approx(-0.1)


def test_a_sector_median_needs_five_companies() -> None:
    few = [{"pe": float(i)} for i in range(1, 5)]
    enough = [*few, {"pe": 5.0}]

    def pe(peers: list) -> dict:
        return next(
            i
            for g in stock_numbers.view({"pe": 9.0}, peers)
            for i in g["items"]
            if i["key"] == "pe"
        )

    assert pe(few)["sector_median"] is None and pe(few)["peers"] == 4
    assert pe(enough)["sector_median"] == 3.0 and pe(enough)["value"] == 9.0


# ── storage ───────────────────────────────────────────────────────────

AS_OF = date(2026, 12, 17)


async def _screen(engine: AsyncEngine, rows: list[tuple[str, int, str, str]]) -> None:
    async with engine.begin() as conn:
        await conn.execute(
            text(
                "INSERT INTO halal_screen_results (as_of, symbol, cik, sic_description, verdict, "
                "reasons, metrics, method, screened_at) VALUES (:d, :s, :c, :sic, :v, '[]', "
                "CAST(:m AS JSONB), 'test', now())"
            ),
            [
                {
                    "d": AS_OF,
                    "s": s,
                    "c": c,
                    "sic": sic,
                    "v": v,
                    "m": json.dumps({"price": 10.0, "shares_outstanding": 10.0}),
                }
                for s, c, sic, v in rows
            ],
        )


class FakeSec:
    def __init__(self, facts: dict | None = None, fail: bool = False) -> None:
        self.facts = facts or {}
        self.fail = fail
        self.asked: list[int] = []

    async def company_facts(self, cik: int) -> dict:
        self.asked.append(cik)
        if self.fail:
            raise RuntimeError("EDGAR is down")
        return {"us-gaap": self.facts}


async def test_peers_are_the_other_halal_companies_of_the_sector(engine: AsyncEngine) -> None:
    software = "Services-Prepackaged Software"
    await _screen(
        engine,
        [
            ("ME", 1, software, "halal"),
            ("PEER", 2, software, "halal"),
            ("FAR", 3, "Electronic Computers", "halal"),
            ("NOT", 4, software, "not_halal"),
        ],
    )
    for s, c in (("ME", 1), ("PEER", 2), ("FAR", 3), ("NOT", 4)):
        await stock_numbers.store(engine, s, c, {"net_income": 5.0})

    peers = await stock_numbers.peers(engine, AS_OF, "Software & internet", "ME")

    assert len(peers) == 1 and peers[0]["pe"] == pytest.approx(20.0)  # 100 / 5


async def test_the_night_reads_the_missing_and_the_stale_first(
    engine: AsyncEngine, monkeypatch: pytest.MonkeyPatch
) -> None:
    from halal_trader.halal import strict

    async def screen(engine, *, on_or_before=None):
        return AS_OF

    monkeypatch.setattr(strict, "newest_screen", screen)
    await _screen(
        engine, [("OLD", 1, "x", "halal"), ("NEW", 2, "x", "halal"), ("NONE", 3, "x", "halal")]
    )
    await stock_numbers.store(engine, "OLD", 1, {})
    await stock_numbers.store(engine, "NEW", 2, {})
    async with engine.begin() as conn:
        await conn.execute(
            text("UPDATE stock_numbers SET computed_at = :t WHERE symbol = 'OLD'"),
            {"t": datetime.now(UTC) - timedelta(days=30)},
        )
    sec = FakeSec(_facts(Revenues=REVENUE))

    assert await stock_numbers.refresh(engine, sec, most=5) == 2
    assert sorted(sec.asked) == [1, 3]  # NEW is fresh
    got = await stock_numbers.stored(engine, "NONE")
    assert got is not None and got["raw"]["revenue"] == pytest.approx(120.0)


async def test_one_company_failing_does_not_stop_the_night(
    engine: AsyncEngine, monkeypatch: pytest.MonkeyPatch
) -> None:
    from halal_trader.halal import strict

    async def screen(engine, *, on_or_before=None):
        return AS_OF

    monkeypatch.setattr(strict, "newest_screen", screen)
    await _screen(engine, [("A", 1, "x", "halal")])

    assert await stock_numbers.refresh(engine, FakeSec(fail=True)) == 0


def test_a_tag_the_company_stopped_using_is_not_this_years_figure() -> None:
    raw = stock_numbers.compute(
        _facts(
            Revenues=REVENUE,
            PaymentsToAcquirePropertyPlantAndEquipment=[_flow("2019-01-01", "2019-12-31", 9.0)],
        )
    )
    assert "capex" not in raw and raw["revenue"] == pytest.approx(120.0)


def test_the_newest_of_two_tags_wins() -> None:
    raw = stock_numbers.compute(
        _facts(
            PaymentsToAcquirePropertyPlantAndEquipment=[_flow("2019-01-01", "2019-12-31", 1.0)],
            PaymentsToAcquireProductiveAssets=[_flow("2025-01-01", "2025-12-31", 8.0)],
        )
    )
    assert raw["capex"] == 8.0


def test_only_the_periodic_reports_count() -> None:
    proxy = {**_flow("2025-01-01", "2025-12-31", 0.0, filed="2026-12-15"), "form": "DEF 14A"}
    raw = stock_numbers.compute(_facts(Revenues=[*REVENUE, proxy]))
    assert raw["revenue"] == pytest.approx(120.0)
