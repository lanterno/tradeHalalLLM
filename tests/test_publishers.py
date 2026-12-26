"""Whose news is it? The feed files by bare ticker since autumn 2026."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

import pytest
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncEngine

from halal_trader.events.publishers import BENZINGA, FISCAL, Background, names_from
from halal_trader.events.store import EventRecord, EventRecorder

NAMES = names_from(
    [
        ("EL", "Estee Lauder"),
        ("COO", "Cooper Companies"),
        ("CF", "CF Industries"),
        ("HII", "Huntington Ingalls"),
    ],
    {"NEWCO": "Newly Listed Holdings, Inc. Class A Common Stock", "CF": "CF Industries Holding"},
)


@pytest.mark.parametrize(
    ("symbol", "headline", "about"),
    [
        ("CF", "CF Industries Reports Third Quarter 2026 Financial Results", True),
        ("CF", "Canaccord Genuity (TSX: CF) Opposes Privatization Plan", False),
        ("EL", "The Estée Lauder Companies Announces Webcast", True),
        ("EL", "EssilorLuxottica Reports Q3 2026 Revenue Growth", False),
        ("COO", "CooperCompanies Announces Fourth Quarter Results", True),
        ("HII", "HII Elects Former CEO to Board of Directors", True),
        ("NEWCO", "Newly Listed Raises Outlook", True),
        ("NEWCO", "Newco Mining Drills 12 Holes", False),
        ("XYZ", "Nothing is known of this ticker", True),
    ],
)
def test_an_article_is_about_the_company_it_names(symbol: str, headline: str, about: bool) -> None:
    assert NAMES.about(symbol, headline, None) is about


def test_a_name_in_the_summary_counts_and_benzinga_is_not_doubted() -> None:
    assert NAMES.about("CF", "Ammonia Plant Sold", "CF Industries said on Tuesday")
    assert not NAMES.trusted("CF", FISCAL, "Ammonia Plant Sold")
    assert NAMES.trusted("CF", BENZINGA, "Ammonia Plant Sold")
    assert NAMES.called("NEWCO") == "Newly Listed Holdings, Inc."


async def test_a_judge_is_told_the_company_and_when_it_last_filed_results(
    engine: AsyncEngine,
) -> None:
    """Fabrinet's results of 2 November came back on 18 December as "fresh within minutes"."""
    async with engine.begin() as conn:
        await conn.execute(
            text(
                "INSERT INTO halal_screen_results (as_of, symbol, cik, sic_description, verdict, "
                "reasons, metrics, method, screened_at) "
                "VALUES ('2026-12-18', 'FN', 1, '', 'halal', '[]', '{}', 't', now())"
            )
        )
        await conn.execute(
            text(
                "INSERT INTO market_assets (symbol, name, exchange, tradable, fractionable, "
                "status, synced_at) "
                "VALUES ('FN', 'Fabrinet Ordinary Shares', 'NYSE', true, true, 'active', now())"
            )
        )
    filed = datetime.now(UTC) - timedelta(days=46)
    await EventRecorder(engine).record(
        [EventRecord("sec", "a", "8-k", "FN", filed, filed, {"items": ["2.02"]})]
    )
    background = Background(engine)
    said = await background.of("FN", FISCAL, "Fabrinet Reports First Quarter Results", "")
    assert said == "Company: Fabrinet\nWhen it last filed results with the SEC is not known."

    async def read(at: datetime) -> str:
        async with engine.begin() as conn:
            await conn.execute(
                text(
                    "INSERT INTO backfill_progress (task, unit, items, done_at) "
                    "VALUES ('filings-of', '1', 0, :at) "
                    "ON CONFLICT (task, unit) DO UPDATE SET done_at = :at"
                ),
                {"at": at},
            )
        return await background.of("FN", FISCAL, "Fabrinet Reports First Quarter Results", "")

    assert (await read(datetime.now(UTC) - timedelta(hours=11))).endswith(
        "Its SEC filings were last read 11 hours ago, when the newest results were 46 days old. "
        "New ones so soon are rare: news of its results is probably of those."
    )
    # Jabil filed at 07:33 and its headline came at 09:31, between two readings: the results
    # the store held were eleven weeks old, and the new ones were not.
    async with engine.begin() as conn:
        await conn.execute(
            text("UPDATE events SET published_at = :at"), {"at": filed - timedelta(days=31)}
        )
    assert (await read(datetime.now(UTC) - timedelta(hours=11))).endswith(
        "when the newest results were 77 days old. "
        "New ones may be out since: whether it has filed any is not known."
    )
    new = datetime.now(UTC) - timedelta(hours=3)
    await EventRecorder(engine).record(
        [EventRecord("sec", "b", "8-k", "FN", new, new, {"items": ["2.02"]})]
    )
    assert (await read(datetime.now(UTC))).endswith("It filed results with the SEC 3 hours ago.")
    other = await background.of("FN", FISCAL, "Fagron Acquires a Compounder", "")
    assert "does not name Fabrinet" in other and "results" not in other
