"""Phase A backfills: parsing each source, point-in-time stamps, resumability."""

from __future__ import annotations

import io
import zipfile
from datetime import UTC, date, datetime
from types import SimpleNamespace
from typing import Any

import pytest
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncEngine

from halal_trader.data.alpaca_market import NewsArticle
from halal_trader.events.history import (
    backfill_insiders,
    backfill_news,
    company_symbol,
    covered_companies,
    eps_rows,
    filing_records,
    insider_records,
    mark_units,
    news_records,
    quarters,
    sold_by_plan,
)


def _article(n: int, symbols: tuple[str, ...], when: datetime) -> NewsArticle:
    return NewsArticle(n, f"h{n}", "s", f"https://x/{n}", "benzinga", symbols, when)


def test_news_keeps_one_event_per_covered_symbol() -> None:
    when = datetime(2024, 3, 5, 14, tzinfo=UTC)
    recs = news_records([_article(1, ("AAPL", "MSFT", "ZZZZ"), when)], {"AAPL", "MSFT"})
    assert [(r.symbol, r.source_id, r.published_at) for r in recs] == [
        ("AAPL", "alpaca:1", when),
        ("MSFT", "alpaca:1", when),
    ]


class _Market:
    def __init__(self) -> None:
        self.days: list[date] = []

    async def news(self, symbols, *, start, end, max_pages):
        self.days.append(start.date())
        return [_article(start.toordinal(), ("AAPL",), start)]


async def test_news_backfill_runs_newest_first_and_resumes(engine: AsyncEngine) -> None:
    market = _Market()
    n = await backfill_news(
        engine, market, symbols={"AAPL"}, start=date(2024, 1, 1), end=date(2024, 1, 3)
    )
    assert n == 3
    assert market.days == [date(2024, 1, 3), date(2024, 1, 2), date(2024, 1, 1)]
    again = _Market()
    assert (
        await backfill_news(
            engine, again, symbols={"AAPL"}, start=date(2023, 12, 31), end=date(2024, 1, 3)
        )
        == 1
    )
    assert again.days == [date(2023, 12, 31)]  # finished days are skipped


def test_filings_are_stamped_at_sec_acceptance_with_their_items() -> None:
    page = {
        "form": ["8-K", "4", "10-Q", "8-K"],
        "filingDate": ["2024-02-21", "2024-02-20", "2024-02-21", "2014-01-01"],
        "acceptanceDateTime": [
            "2024-02-21T21:20:05.000Z",
            "2024-02-20T21:00:00.000Z",
            "2024-02-21T21:30:00.000Z",
            "2014-01-01T12:00:00.000Z",
        ],
        "accessionNumber": ["a1", "a2", "a3", "a4"],
        "items": ["2.02,9.01", "", "", "8.01"],
        "reportDate": ["2024-02-21", "", "2024-01-28", ""],
        "primaryDocument": ["d.htm", "", "q.htm", ""],
    }
    recs = filing_records(page, "NVDA")
    assert [(r.kind, r.source_id) for r in recs] == [("8-k", "a1"), ("10-q", "a3")]
    assert recs[0].published_at == datetime(2024, 2, 21, 21, 20, 5, tzinfo=UTC)
    assert recs[0].payload["items"] == ["2.02", "9.01"]


def _zip(files: dict[str, list[list[str]]]) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        for name, rows in files.items():
            zf.writestr(name, "\n".join("\t".join(r) for r in rows) + "\n")
    return buf.getvalue()


def test_insider_purchases_and_sales_of_covered_companies_from_the_data_set() -> None:
    blob = _zip(
        {
            "SUBMISSION.tsv": [
                ["ACCESSION_NUMBER", "FILING_DATE", "DOCUMENT_TYPE", "ISSUERCIK", "AFF10B5ONE"],
                ["acc1", "31-JAN-2024", "4", "0000320193", "0"],
                ["acc2", "31-JAN-2024", "4", "0000999999", "0"],  # not covered
                ["acc3", "01-FEB-2024", "4", "0000320193", "1"],
            ],
            "REPORTINGOWNER.tsv": [
                ["ACCESSION_NUMBER", "RPTOWNERCIK", "RPTOWNER_RELATIONSHIP", "RPTOWNER_TITLE"],
                ["acc1", "0001", "Officer", "CEO"],
                ["acc3", "0002", "Director", ""],
            ],
            "NONDERIV_TRANS.tsv": [
                [
                    "ACCESSION_NUMBER",
                    "NONDERIV_TRANS_SK",
                    "TRANS_DATE",
                    "TRANS_CODE",
                    "TRANS_SHARES",
                    "TRANS_PRICEPERSHARE",
                    "SHRS_OWND_FOLWNG_TRANS",
                    "DIRECT_INDIRECT_OWNERSHIP",
                ],
                ["acc1", "1", "29-JAN-2024", "P", "1000", "10.5", "5000", "D"],
                ["acc1", "2", "29-JAN-2024", "A", "50", "0", "5050", "D"],  # a grant: ignored
                ["acc2", "3", "29-JAN-2024", "P", "1", "1", "1", "D"],
                ["acc3", "4", "30-JAN-2024", "S", "200", "20", "0", "I"],
            ],
        }
    )
    recs = insider_records(blob, {320193: "AAPL"})
    assert [(r.kind, r.symbol, r.source_id) for r in recs] == [
        ("insider_buy", "AAPL", "acc1:1"),
        ("insider_sell", "AAPL", "acc3:4"),
    ]
    buy, sell = recs
    assert buy.payload["value"] == 10_500.0 and buy.payload["titles"] == ["CEO"]
    # Filing date only: stamped 17:00 New York, so usable from the next session.
    assert buy.published_at == datetime(2024, 1, 31, 22, tzinfo=UTC)
    assert sell.payload["plan_10b5_1"] is True and sell.payload["direct"] is False


def test_a_sale_from_before_the_plan_box_is_not_called_unplanned() -> None:
    assert sold_by_plan("1", date(2024, 2, 1)) is True
    assert sold_by_plan("0", date(2024, 2, 1)) is False
    assert sold_by_plan(None, date(2024, 2, 1)) is None
    assert (
        sold_by_plan("", date(2020, 2, 1)) is None and sold_by_plan("0", date(2020, 2, 1)) is None
    )


class _Files:
    """The SEC's site, with some of the data sets in each of its two folders."""

    def __init__(self, **found: str) -> None:
        self.found = found
        self.asked: list[str] = []

    async def _fetch(self, url: str) -> Any:
        self.asked.append(url)
        quarter = url.rsplit("/", 1)[1][:6]
        if self.found.get(f"q{quarter}") not in url.split("/"):
            return None
        empty = [["ACCESSION_NUMBER"]]
        names = ("SUBMISSION.tsv", "REPORTINGOWNER.tsv", "NONDERIV_TRANS.tsv")
        return SimpleNamespace(content=_zip(dict.fromkeys(names, empty)))


async def test_insider_files_are_found_in_either_folder_and_missed_when_overdue(
    engine: AsyncEngine,
) -> None:
    sec: Any = _Files(q2026q1="structureddata", q2026q2="datastandardsinnovation")
    window = {"start": date(2026, 1, 1), "end": date(2026, 11, 15)}
    await backfill_insiders(engine, sec, {}, **window)  # the third quarter is not overdue yet
    before = len(sec.asked)
    with pytest.raises(RuntimeError, match="2026q3 is not at the SEC's known addresses"):
        await backfill_insiders(engine, sec, {}, start=date(2026, 1, 1), end=date(2026, 12, 26))
    assert all("2026q3" in u or "2026q4" in u for u in sec.asked[before:])


def test_eps_rows_keep_durations_with_their_filing_date() -> None:
    payload = {
        "units": {
            "USD/shares": [
                {
                    "start": "2024-01-29",
                    "end": "2024-04-28",
                    "val": 5.98,
                    "accn": "a",
                    "fy": 2025,
                    "fp": "Q1",
                    "form": "10-Q",
                    "filed": "2024-05-29",
                },
                {
                    "end": "2024-04-28",
                    "val": 1.0,
                    "accn": "b",
                    "form": "10-Q",
                    "filed": "2024-05-29",
                },
            ]
        }
    }
    (row,) = eps_rows(1045810, "EarningsPerShareDiluted", payload)
    assert row["filed"] == date(2024, 5, 29) and row["val"] == 5.98


def test_quarters_cover_the_window() -> None:
    assert quarters(date(2025, 11, 1), date(2026, 4, 2)) == ["2026q1", "2026q2"]


async def test_backfilled_events_are_queryable(engine: AsyncEngine) -> None:
    await backfill_news(
        engine, _Market(), symbols={"AAPL"}, start=date(2024, 1, 1), end=date(2024, 1, 1)
    )
    async with engine.connect() as conn:
        row = (await conn.execute(text("SELECT payload->>'backfill' AS b FROM events"))).one()
    assert row.b == "true"


async def _units(engine: AsyncEngine) -> dict[str, int]:
    async with engine.connect() as conn:
        rows = await conn.execute(
            text("SELECT unit, items FROM backfill_progress WHERE task = 'test'")
        )
        return {r.unit: r.items for r in rows}


async def test_marks_on_an_open_connection_commit_and_roll_back_with_it(
    engine: AsyncEngine,
) -> None:
    async with engine.begin() as conn:
        await mark_units(object(), "test", {"a": 1, "b": 2}, conn=conn)  # type: ignore[arg-type]
        assert await _units(engine) == {}  # the caller's transaction, not committed yet
    assert await _units(engine) == {"a": 1, "b": 2}
    with pytest.raises(RuntimeError, match="the caller failed"):
        async with engine.begin() as conn:
            await mark_units(engine, "test", {"c": 3}, conn=conn)
            raise RuntimeError("the caller failed")
    assert await _units(engine) == {"a": 1, "b": 2}
    await mark_units(engine, "test", {"a": 5})  # a transaction of its own, upserting
    await mark_units(engine, "test", {})
    assert await _units(engine) == {"a": 5, "b": 2}


# ── one symbol per company ────────────────────────────────────

TODAY = date(2026, 10, 11)


def test_a_company_screened_as_often_under_its_old_ticker_takes_the_current_one() -> None:
    assert company_symbol({"IAC": 29, "PPLI": 29}, on=TODAY) == "PPLI"
    assert company_symbol({"PPLI": 29, "IAC": 29}, on=TODAY) == "PPLI"


def test_the_current_ticker_wins_even_when_screened_less_often() -> None:
    assert company_symbol({"DWDP": 43, "DD": 8}, on=TODAY) == "DD"


def test_the_newest_of_several_tickers_wins() -> None:
    assert company_symbol({"SWHC": 3, "AOBC": 5, "SWBI": 1}, on=TODAY) == "SWBI"


def test_a_ticker_taken_over_at_once_belongs_to_the_company_that_took_it() -> None:
    # Gardner Denver's GDI became IR when Ingersoll-Rand plc's IR became TT.
    assert company_symbol({"GDI": 5, "IR": 5}, on=TODAY) == "IR"
    assert company_symbol({"IR": 9, "TT": 3}, on=TODAY) == "TT"


def test_a_rename_counts_only_once_the_old_ticker_named_the_company() -> None:
    # IAC was the old IAC (now Match Group) to 2020-06-30.
    assert company_symbol({"IAC": 29, "PPLI": 29}, on=date(2020, 6, 30)) == "IAC"
    assert company_symbol({"IAC": 29, "PPLI": 29}, on=date(2020, 7, 1)) == "PPLI"


def test_unrelated_symbols_take_the_most_screened_then_the_first_alphabetically() -> None:
    assert company_symbol({"UA": 23, "UAA": 36}, on=TODAY) == "UAA"
    assert company_symbol({"GOOGL": 43, "GOOG": 43}, on=TODAY) == "GOOG"
    assert company_symbol({"AAPL": 1}, on=TODAY) == "AAPL"


async def _screen(engine: AsyncEngine, rows: list[tuple[int, str, int]]) -> None:
    """(cik, symbol, n): n quarterly screens of ``symbol`` under ``cik``."""
    quarters_ends = [date(2016, 9, 30), date(2016, 12, 31), date(2017, 3, 31)]
    async with engine.begin() as conn:
        await conn.execute(
            text(
                "INSERT INTO halal_screen_results (as_of, symbol, cik, sic_description, "
                "verdict, reasons, metrics, method, screened_at) "
                "VALUES (:a, :s, :c, '', 'halal', '[]', '{}', 't', now())"
            ),
            [{"a": a, "s": s, "c": c} for c, s, n in rows for a in quarters_ends[:n]],
        )


async def test_covered_companies_give_a_renamed_company_its_current_ticker(
    engine: AsyncEngine,
) -> None:
    await _screen(
        engine,
        [
            (1800227, "IAC", 3),
            (1800227, "PPLI", 3),
            (1652044, "GOOG", 3),
            (1652044, "GOOGL", 3),
            (1336917, "UA", 2),
            (1336917, "UAA", 3),
            (320193, "AAPL", 1),
        ],
    )
    assert await covered_companies(engine) == {
        1800227: "PPLI",
        1652044: "GOOG",
        1336917: "UAA",
        320193: "AAPL",
    }
    assert (await covered_companies(engine, on=date(2020, 6, 30)))[1800227] == "IAC"
