"""The list the phone searches: every name on the newest screen, with where it stands."""

from __future__ import annotations

import json
from datetime import date
from types import SimpleNamespace
from typing import Any

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncEngine

from halal_trader.find import names
from halal_trader.portfolio import stock_page
from halal_trader.web import app as web_app

PASSING = {
    "debt_ratio": 0.05,
    "cash_ratio": 0.04,
    "receivables_ratio": 0.02,
    "impure_income_ratio": 0.001,
    "market_cap": 1_234_567_890.0,
    "funds": {"SPUS": "holds", "HLAL": "holds"},
}


def _row(symbol: str, verdict: str, *reasons: str, name: str = "", **metrics: Any) -> Any:
    return SimpleNamespace(
        symbol=symbol,
        verdict=verdict,
        reasons=list(reasons),
        metrics=metrics,
        sic_description="Services-Prepackaged Software",
        name=name or f"{symbol} Inc. Common Stock",
    )


def test_a_passing_stock_has_its_grade_and_the_names_a_person_types() -> None:
    row = _row("META", "halal", name="Meta Platforms, Inc. Class A Common Stock", **PASSING)
    got = names.entry(row)
    assert (got["name"], got["state"], got["grade"]) == (
        "Meta Platforms, Inc. Class A",
        "passes",
        "A+",
    )
    assert got["why"] == "Its own numbers pass, and both halal funds hold it."
    assert got["funds"] == {"SPUS": "holds", "HLAL": "holds"}
    assert got["market_cap"] == 1.23e9
    assert {"Facebook", "Instagram", "FB"} <= set(got["also"])
    assert len(got["also"]) == len(set(got["also"]))


def test_a_failing_stock_says_why_and_has_no_grade() -> None:
    got = names.entry(_row("DEBT", "not_halal", "x 41% >= 30%", debt_ratio=0.41))
    assert (got["state"], got["grade"]) == ("fails", None)
    assert got["why"] == "Debt: 41.0% of its market value. The limit is 30%."
    assert "funds" not in got and "also" not in got  # nothing known, nothing sent


@pytest.mark.parametrize(
    ("listed", "own"),
    [
        (
            "GraniteShares ETF Trust GraniteShares 2x Long AMD Daily ETF",
            "GraniteShares 2x Long AMD Daily ETF",
        ),
        (
            "First Trust Exchange-Traded Fund VI First Trust RBA American Industrial ETF",
            "First Trust RBA American Industrial ETF",
        ),
        (
            "Tidal Trust II Defiance Daily Target 2X Long IONQ ETF",
            "Defiance Daily Target 2X Long IONQ ETF",
        ),
        (
            "J.P. Morgan Exchange-Traded Fund Trust JPMorgan Nasdaq Equity Premium Income ETF",
            "JPMorgan Nasdaq Equity Premium Income ETF",
        ),
        ("First Trust NASDAQ-100 Sector Index Fund", "First Trust NASDAQ-100 Sector Index Fund"),
        ("ProShares UltraPro QQQ", "ProShares UltraPro QQQ"),
        ("iShares Bitcoin Trust ETF Shares", "iShares Bitcoin Trust ETF Shares"),
    ],
)
def test_a_fund_is_listed_by_its_own_name(listed: str, own: str) -> None:
    got = names.entry(_row("FUND", "doubtful", "not computable: industry code", name=listed))
    assert (got["name"], got["state"], got["sector"]) == (own, "fund", None)


@pytest.mark.parametrize(
    ("listed", "called"),
    [
        ("Bank of New York Mellon Corporation", "Bank of New York Mellon Corporation"),
        ("Bio-Rad Laboratories, Inc.Class A Common Stock", "Bio-Rad Laboratories, Inc. Class A"),
        ("Shopify Inc. Class A subordinate voting shares", "Shopify Inc. Class A"),
        ("Ingersoll Rand Inc. New Common Stock", "Ingersoll Rand Inc."),
        ("Franklin Resources Inc. New", "Franklin Resources Inc."),
    ],
)
def test_a_company_is_called_by_its_whole_name(listed: str, called: str) -> None:
    assert names.entry(_row("CO", "halal", name=listed, **PASSING))["name"] == called


def test_a_market_value_that_is_not_one_is_not_sent() -> None:
    adr = "not computable: market cap (foreign issuer: ADR ratio unknown)"
    # Taiwan Semiconductor would sort above Apple: its US share stands for five.
    for row in (
        _row("TSM", "doubtful", adr, market_cap=6.62e12),
        _row("HSBC", "not_halal", name="HSBC Holdings plc ADS", market_cap=1.07e12),
        _row("IP", "not_halal", "x 41% >= 30%", market_cap=-26.6e9),
        _row("NEW", "doubtful", market_cap=None),
    ):
        assert names.entry(row)["market_cap"] is None


def test_a_preferred_share_is_not_what_the_funds_hold() -> None:
    row = _row(
        "GOOGM",
        "doubtful",
        "not computable: a preferred share (the screen reads a company's common stock)",
        name="Alphabet Inc. Depositary Shares of Series A Mandatory Convertible Preferred Stock",
        funds={"SPUS": "holds", "HLAL": "holds"},
    )
    row.as_of = date(2026, 12, 18)
    assert "funds" not in names.entry(row) and stock_page.halal_view(row)["funds"] is None


async def _seed(engine: AsyncEngine) -> None:
    async with engine.begin() as conn:
        for as_of, symbol, verdict, reasons, metrics in (
            (date(2026, 12, 11), "OLD", "halal", [], PASSING),
            (date(2026, 12, 18), "AAA", "halal", [], PASSING),
            (date(2026, 12, 18), "BBB", "not_halal", ["business activity: tobacco products"], {}),
        ):
            await conn.execute(
                text(
                    "INSERT INTO halal_screen_results (as_of, symbol, sic_description, verdict, "
                    "reasons, metrics, method, screened_at) VALUES (:a, :s, '', :v, "
                    "CAST(:r AS JSONB), CAST(:m AS JSONB), 'aaoifi-sec-v16', now())"
                ),
                {
                    "a": as_of,
                    "s": symbol,
                    "v": verdict,
                    "r": json.dumps(reasons),
                    "m": json.dumps(metrics),
                },
            )
        await conn.execute(
            text(
                "INSERT INTO market_assets (symbol, name, exchange, tradable, fractionable, "
                "status, synced_at) VALUES ('AAA', 'Triple A Inc. Common Stock', 'NYSE', true, "
                "true, 'active', now())"
            )
        )


@pytest.fixture
def client(database_url, tmp_path, monkeypatch):
    monkeypatch.setenv("LOG_DIR", str(tmp_path / "logs"))
    monkeypatch.setenv("DATA_DIR", str(tmp_path / "data"))
    from halal_trader import config

    monkeypatch.setattr(config, "_settings", None)
    with TestClient(web_app.create_app()) as c:
        yield c
    config._settings = None


async def test_the_list_is_the_newest_screens_and_the_two_funds(
    engine: AsyncEngine, client
) -> None:
    assert client.get("/api/market/names").json() == {"unavailable": "no halal screen is on file"}
    await _seed(engine)
    body = client.get("/api/market/names").json()
    assert body["screen"] == "2026-12-18"
    by = {n["symbol"]: n for n in body["names"]}
    assert list(by) == ["AAA", "BBB", "SPUS", "HLAL"]
    assert by["AAA"]["name"] == "Triple A Inc." and by["BBB"]["name"] == "BBB"
    assert by["BBB"]["why"] == "It sells tobacco."
    assert by["SPUS"]["page"] is False and "page" not in by["AAA"]


def test_a_stocks_page_says_the_same_in_the_same_words() -> None:
    row = _row("AAA", "halal", **PASSING, impure_income_estimated=1.0)
    row.as_of = date(2026, 12, 18)
    page = stock_page.halal_view(row)
    listed = names.entry(row)
    assert (page["state"], page["why"], page["funds"]) == (
        listed["state"],
        listed["why"],
        listed["funds"],
    )
    assert page["estimated"] is True and page["verdict"] == "halal"
