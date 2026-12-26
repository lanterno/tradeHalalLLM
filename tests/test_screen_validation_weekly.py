"""The weekly screen-vs-ETF check: stored for the digest, a large unheld pass reported."""

from __future__ import annotations

import json
from datetime import date

from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncEngine

from halal_trader.compliance.aaoifi import UNOPENED
from halal_trader.compliance.foreign import FOREIGN_HELD_BACK, jumped
from halal_trader.compliance.index_veto import UNREAD, UNVERIFIED
from halal_trader.research.daily import _validate_screen

TODAY = date(2026, 10, 9)


async def _seed(engine: AsyncEngine, verdicts: dict[str, tuple[str, float]]) -> None:
    async with engine.begin() as conn:
        await conn.execute(
            text(
                "INSERT INTO halal_screen_results (as_of, symbol, sic_description, verdict, "
                "reasons, metrics, method, screened_at) VALUES (:a, :s, '', :v, '[]', "
                "CAST(:m AS JSONB), 'test', now())"
            ),
            [
                {"a": TODAY, "s": s, "v": v, "m": json.dumps({"market_cap": cap})}
                for s, (v, cap) in verdicts.items()
            ],
        )
        await conn.execute(
            text(
                "INSERT INTO etf_holdings (etf, filed, period_end, ticker, name, cusip, "
                "weight_pct) VALUES ('SPUS', :f, :p, :t, :t, :t, 1.0)"
            ),
            [{"f": date(2026, 9, 1), "p": date(2026, 7, 31), "t": t} for t in ("AAA", "BBB")],
        )


async def _beat(engine: AsyncEngine) -> dict:  # type: ignore[type-arg]
    async with engine.connect() as conn:
        return dict(
            (
                await conn.execute(
                    text("SELECT detail FROM heartbeats WHERE component = 'screen.validation'")
                )
            ).scalar_one()
        )


async def test_agreement_is_stored_and_a_clean_screen_raises_nothing(engine: AsyncEngine) -> None:
    await _seed(engine, {"AAA": ("halal", 2e11), "BBB": ("not_halal", 2e11), "SML": ("halal", 1e9)})

    assert await _validate_screen(engine, TODAY) == []
    beat = await _beat(engine)
    assert beat["agreement"] == 0.5
    assert beat["large_passes_no_etf_holds"] == []
    assert beat["missing_data"] == []


async def test_a_large_pass_no_etf_holds_is_reported(engine: AsyncEngine) -> None:
    await _seed(engine, {"AAA": ("halal", 2e11), "BIG": ("halal", 9e11)})

    errors = await _validate_screen(engine, TODAY)
    assert errors and "BIG" in errors[0]
    assert (await _beat(engine))["large_passes_no_etf_holds"] == ["BIG"]


async def test_a_pass_whose_interest_expense_implies_heavy_debt_is_reported(
    engine: AsyncEngine,
) -> None:
    await _seed(engine, {"AAA": ("halal", 2e11), "BBB": ("not_halal", 2e11)})
    async with engine.begin() as conn:
        await conn.execute(
            text(
                "INSERT INTO halal_screen_results (as_of, symbol, sic_description, verdict, "
                "reasons, metrics, method, screened_at) VALUES (:a, 'SM', '', 'halal', '[]', "
                "CAST(:m AS JSONB), 'test', now())"
            ),
            {"a": TODAY, "m": json.dumps({"market_cap": 7.7e9, "implied_debt_ratio": 0.37})},
        )

    errors = await _validate_screen(engine, TODAY)

    assert any("interest expense" in e and "SM" in e for e in errors)
    beat = await _beat(engine)
    assert beat["implied_debt_suspects"] == ["SM"]
    assert beat["rejected_by"] == {"ratio": 1}  # BBB, held by the ETF and rejected


async def test_a_large_foreign_company_a_world_fund_holds_is_no_regression(
    engine: AsyncEngine,
) -> None:
    await _seed(engine, {"AAA": ("halal", 2e11), "SHOP": ("halal", 1.4e11)})
    async with engine.begin() as conn:
        await conn.execute(
            text(
                "UPDATE halal_screen_results SET metrics = metrics || "
                """'{"funds": {"SPWO": "holds", "HLAL": "silent"}}' WHERE symbol = 'SHOP'"""
            )
        )
    assert await _validate_screen(engine, TODAY) == []


async def test_the_companies_waiting_to_be_read_are_named(engine: AsyncEngine) -> None:
    waits = f"{UNVERIFIED}{UNREAD}; impermissible revenue is not in SEC data and no Shariah index"
    await _seed(
        engine, {"AAA": ("halal", 2e11), "NEW": ("doubtful", 1e9), "BAR": ("doubtful", 1e9)}
    )
    async with engine.begin() as conn:
        for symbol, reason in (("NEW", waits), ("BAR", f"{UNVERIFIED}restaurants (alcohol, pork)")):
            await conn.execute(
                text(
                    "UPDATE halal_screen_results SET reasons = CAST(:r AS JSONB) WHERE symbol = :s"
                ),
                {"s": symbol, "r": json.dumps([reason])},
            )
    assert await _validate_screen(engine, TODAY) == [
        "screen: 1 pass on their numbers and wait for somebody to read what they do "
        "(compliance/businesses_read.py): NEW"
    ]
    assert (await _beat(engine))["unread"] == ["NEW"]


async def test_a_foreign_company_whose_row_no_longer_serves_is_named(engine: AsyncEngine) -> None:
    """Rows end as the new annual reports arrive; the companies turned doubtful in silence."""
    newer = "accounts (foreign issuer: those read are to 2025-12-31, and it filed newer ones on "
    reasons = {
        "ENDS": f"not computable: {newer}2027-02-20)",
        "JUMP": f"not computable: {jumped(date(2026, 10, 6))}",
        "NONE": f"not computable: {UNOPENED}",  # nobody has read it: nothing ended
        "GAPS": "not computable: accounts (foreign issuer: its report gives no figure for leases)",
        "HELD": FOREIGN_HELD_BACK,
    }
    await _seed(engine, {"AAA": ("halal", 2e11), **dict.fromkeys(reasons, ("doubtful", 1e9))})
    async with engine.begin() as conn:
        for symbol, reason in reasons.items():
            await conn.execute(
                text(
                    "UPDATE halal_screen_results SET reasons = CAST(:r AS JSONB) WHERE symbol = :s"
                ),
                {"s": symbol, "r": json.dumps([reason])},
            )
    (said,) = await _validate_screen(engine, TODAY)
    assert said.startswith("screen: 2 foreign companies cannot be judged on the accounts we read")
    assert "ENDS, those read are to 2025-12-31, and it filed newer ones on 2027-02-20; " in said
    assert "JUMP, its US price jumped on 2026-10-06" in said
    assert set((await _beat(engine))["foreign_rows_unused"]) == {"ENDS", "JUMP"}
