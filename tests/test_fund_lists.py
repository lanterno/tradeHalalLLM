"""The funds' daily lists: read as their houses write them, and refused unless they look whole."""

from __future__ import annotations

import io
import zipfile
from collections.abc import Callable
from datetime import date, timedelta
from pathlib import Path

import httpx
import pytest
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncEngine

from halal_trader.compliance import fund_lists
from halal_trader.compliance.etf_holdings import Holding
from halal_trader.compliance.fund_lists import (
    BadList,
    DailyList,
    FundHouses,
    Kept,
    check,
    parse_csv,
    parse_spdr,
    read_lists,
    store_lists,
)

TODAY = date(2026, 12, 21)
HEAD = "Date,Account,StockTicker,CUSIP,SecurityName,Shares,Price,MarketValue,Weightings\n"


def _csv(
    fund: str, tickers: list[str], day: str = "12/21/2026", weight: float | None = None
) -> str:
    each = weight if weight is not None else 100 / len(tickers)
    return HEAD + "".join(
        f"{day},{fund},{t},{i:09d},{t} Inc,10,5,50,{each}%\n" for i, t in enumerate(tickers)
    )


def _tickers(n: int, letter: str = "A") -> list[str]:
    return [f"{letter}{chr(65 + i // 26)}{chr(65 + i % 26)}" for i in range(n)]


def spreadsheet(rows: list[list[str | None]]) -> bytes:
    """A spreadsheet as State Street's: every text shared, every number in place."""
    texts: list[str] = []
    body = []
    for n, row in enumerate(rows, 1):
        cells = []
        for column, value in zip("ABCDEFGH", row, strict=False):
            if value is None:
                continue
            try:
                float(value)
                cells.append(f'<c r="{column}{n}"><v>{value}</v></c>')
            except ValueError:
                texts.append(value)
                cells.append(f'<c r="{column}{n}" t="s"><v>{len(texts) - 1}</v></c>')
        body.append(f'<row r="{n}">{"".join(cells)}</row>')
    ns = 'xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main"'
    out = io.BytesIO()
    with zipfile.ZipFile(out, "w") as z:
        z.writestr(
            "xl/sharedStrings.xml",
            f"<sst {ns}>{''.join(f'<si><t>{t}</t></si>' for t in texts)}</sst>",
        )
        z.writestr(
            "xl/worksheets/sheet1.xml",
            f"<worksheet {ns}><sheetData>{''.join(body)}</sheetData></worksheet>",
        )
    return out.getvalue()


def _spdr(tickers: list[str], day: str = "18-Dec-2026") -> bytes:
    return spreadsheet(
        [
            ["Fund Name:", "S and P 500 ETF"],
            ["Ticker Symbol:", "SPYM"],
            ["Holdings:", f"As of {day}"],
            [],
            ["Name", "Ticker", "Identifier", "SEDOL", "Weight", "Sector"],
            *([f"{t} INC", t, "037833100", "x", str(100 / len(tickers)), "-"] for t in tickers),
            ["S P500 EMINI FUT  MAR27", "ESH7", "ADI2W97B3", "-", "0.005", "-"],
            ["CONTRA HOLOGIC", "2602335D", "436CVR021", "-", "3.0E-6", "-"],
            ["US DOLLAR", "-", "999USDZ92", "-", "0.2", "-"],
            [],
            ["Investing involves risk."],
            [],
        ]
    )


# ── reading ───────────────────────────────────────────────────────────


def test_a_houses_csv_keeps_companies_and_drops_cash_rights_and_worthless_lines() -> None:
    body = (
        "﻿"
        + HEAD
        + "12/21/2026,HLAL,BRK/B,84670702,Berkshire Hathaway Inc,10,5,50,40.00%\n"
        + "12/21/2026,HLAL,ABT,2.82E+06,Abbott Laboratories,10,5,50,59.00%\n"
        + "12/21/2026,HLAL,2602335D,BBG01Y2F01K3,TPG Inc,5608,0,0,0.00%\n"
        + "12/21/2026,HLAL,Cash&Other,Cash&Other,Cash & Other,1,1,1515858.84,1.00%\n"
        + "12/21/2026,HLAL,JPY,CASHJPY,JAPANESE YEN,26752,1,165.47,0.00%\n"
        + "09/18/2026,HLAL,ZBH,98956P102,ZIMMER BIOMET HOLDINGS INC,1,1,94.25,0.05%\n"
    )
    got = parse_csv("HLAL", body)
    assert got.day == TODAY and got.weights == pytest.approx(100.0)
    assert got.holdings == [
        Holding("BRK.B", "Berkshire Hathaway Inc", "084670702", 40.0),  # the lost zero is back
        Holding("ABT", "Abbott Laboratories", "N/A", 59.0),  # a CUSIP the sheet rounded away
    ]


def test_a_foreign_listing_is_kept_by_name_without_its_local_ticker() -> None:
    body = HEAD + "12/21/2026,SPWO,SHOP CN,BX865C7,Shopify Inc,10,5,50,1.06%\n"
    assert parse_csv("SPWO", body).holdings == [Holding(None, "Shopify Inc", "N/A", 1.06)]


def test_a_line_with_a_weight_and_no_value_is_a_gap_not_a_company_sold() -> None:
    # Sixty empty cells in SPUS's real file made sixty exclusions, the weights still whole.
    body = HEAD + "12/21/2026,SPUS,ABT,002824100,Abbott Laboratories,10,5,,59.00%\n"
    with pytest.raises(BadList, match="Abbott Laboratories has a weight and no value"):
        parse_csv("SPUS", body)


def test_what_a_database_would_refuse_is_cleaned_and_a_placeholder_is_no_cusip() -> None:
    body = HEAD + "12/21/2026,SPUS,AAA,000000000,Triple\x00A\tInc,10,5,50,1%\n"
    assert parse_csv("SPUS", body).holdings == [Holding("AAA", "Triple A Inc", "N/A", 1.0)]


@pytest.mark.parametrize("body", ["", "<html>moved</html>", HEAD, HEAD.replace("Date", "Day")])
def test_a_file_without_lines_is_no_list(body: str) -> None:
    with pytest.raises(BadList):
        parse_csv("SPUS", body)


def test_a_date_written_another_way_is_refused_not_guessed() -> None:
    with pytest.raises(BadList, match="date"):
        parse_csv("SPUS", _csv("SPUS", ["AAPL"], day="2026-12-21"))


def test_the_sp_500_funds_spreadsheet_gives_its_companies_only() -> None:
    got = parse_spdr("SPYM", _spdr(["AAPL", "BF.B"]))
    assert got.day == date(2026, 12, 18)
    assert [h.ticker for h in got.holdings] == ["AAPL", "BF.B"]
    assert got.weights == pytest.approx(100.205, abs=0.001)


def test_another_funds_file_is_not_this_funds_list() -> None:
    # Wahed's two sheets look alike: HLAL's 200 companies would do for UMMA's.
    with pytest.raises(BadList, match="lines of HLAL"):
        parse_csv("UMMA", _csv("HLAL", _tickers(200)))
    with pytest.raises(BadList, match="lines of SPYM"):
        parse_spdr("SPYG", _spdr(_tickers(200)))


def test_a_missing_weight_does_not_end_the_spreadsheet_early() -> None:
    # Without the weight of its 482nd company the rest were dropped, and SPUS fell silent on them.
    head: list[list[str | None]] = [
        ["Ticker Symbol:", "SPYM"],
        ["Holdings:", "As of 18-Dec-2026"],
        ["Name", "Ticker", "Identifier", "SEDOL", "Weight"],
    ]
    lines: list[list[str | None]] = [
        ["A INC", "A", "037833100", "x", "60"],
        ["B INC", "B", "037833101", "x", None],
    ]
    with pytest.raises(BadList, match="B INC has no ticker or no weight"):
        parse_spdr("SPYM", spreadsheet([*head, *lines, ["C INC", "C", "037833102", "x", "40"]]))
    with pytest.raises(BadList, match="D INC has no ticker or no weight"):
        parse_spdr("SPYM", spreadsheet([*head, ["D INC", None, "037833102", "x", "40"]]))


def test_a_spreadsheet_that_changed_shape_is_refused() -> None:
    with pytest.raises(BadList):
        parse_spdr("SPYM", b"<html>not found</html>")
    with pytest.raises(BadList, match="columns"):
        said: list[list[str | None]] = [["Ticker Symbol:", "SPYM"]]
        dated: list[str | None] = ["Holdings:", "As of 18-Dec-2026"]
        parse_spdr("SPYM", spreadsheet([*said, dated, ["Name", "Symbol"]]))
    with pytest.raises(BadList, match="date"):
        parse_spdr("SPYM", spreadsheet([*said, ["Name", "Ticker"]]))


# ── is it whole? ──────────────────────────────────────────────────────


def _list(n: int = 200, day: date = TODAY, weights: float = 100.0) -> DailyList:
    return DailyList("SPUS", day, [Holding(t, t, "N/A", 0.5) for t in _tickers(n)], weights)


def test_a_whole_recent_list_counts() -> None:
    check(_list(), today=TODAY, last=_tickers(210), newest=TODAY)
    check(_list(day=TODAY + timedelta(days=1)), today=TODAY)  # dated by the session ahead
    # A tenth of HLAL's companies changed in the autumn of 2024: that is a review, not a gap.
    check(_list(), today=TODAY, last=[*_tickers(180), *_tickers(24, "B")])


@pytest.mark.parametrize(
    ("got", "last", "why"),
    [
        (_list(day=TODAY - timedelta(days=11)), [], "no list since"),
        (_list(day=TODAY + timedelta(days=5)), [], "still to come"),
        (_list(184), [], "184 companies"),
        (_list(weights=96.9), [], "weights"),  # SPUS's own file without its last 62 lines
        (_list(weights=130.0), [], "weights"),
        (_list(), _tickers(200, "B"), "only 0% of the last"),
        (_list(), [*_tickers(150), *_tickers(50, "B")], "only 75% of the last"),
    ],
)
def test_a_list_that_does_not_look_whole_is_refused(
    got: DailyList, last: list[str], why: str
) -> None:
    with pytest.raises(BadList, match=why):
        check(got, today=TODAY, last=last)


def test_an_older_file_put_back_does_not_displace_the_newer_list() -> None:
    with pytest.raises(BadList, match="older than the last one"):
        check(_list(day=TODAY - timedelta(days=3)), today=TODAY, newest=TODAY)


# ── fetching and storing ──────────────────────────────────────────────


def houses(answers: dict[str, bytes | str | int]) -> FundHouses:
    """Houses that serve ``answers`` (fund -> body, or a status) and 404 for the others."""

    def handler(request: httpx.Request) -> httpx.Response:
        assert (
            "@" not in request.headers["User-Agent"]
        )  # whose reader this is, is nobody's business
        for fund, source in fund_lists.SOURCES.items():
            if str(request.url) == source.url:
                answer = answers.get(fund, 404)
                if isinstance(answer, int):
                    return httpx.Response(answer)
                return httpx.Response(200, content=answer)
        raise AssertionError(request.url)

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    return FundHouses(client=client, spacing_s=0.0)


async def _stored(engine: AsyncEngine) -> list[tuple[str, date, date, int]]:
    async with engine.connect() as conn:
        rows = await conn.execute(
            text(
                "SELECT etf, filed, period_end, count(*) FROM etf_holdings "
                "GROUP BY 1, 2, 3 ORDER BY 1, 2, 3"
            )
        )
        return [tuple(r) for r in rows]  # type: ignore[misc]


WHOLE: dict[str, bytes | str | int] = {
    "SPUS": _csv("SPUS", _tickers(200)),
    "HLAL": _csv("HLAL", _tickers(200), day="12/22/2026"),  # the session about to open
    "SPWO": _csv("SPWO", _tickers(310, "B")),
    "UMMA": _csv("UMMA", _tickers(80, "C")),
    "SPYM": _spdr([*_tickers(260), *_tickers(240, "D")]),
}


async def test_every_list_is_kept_once_and_only_the_two_boards_in_the_table(
    engine: AsyncEngine, tmp_path: Path
) -> None:
    kept = Kept(tmp_path)
    lists, problems = await read_lists(houses(WHOLE), engine, TODAY, kept)
    assert problems == [] and set(lists) == set(WHOLE)
    assert await store_lists(engine, lists, kept) == 5
    assert await _stored(engine) == [("HLAL", TODAY, TODAY, 200), ("SPUS", TODAY, TODAY, 200)]
    assert {p.name for p in kept.root.iterdir()} == {
        "SPWO-2026-12-21.json",
        "UMMA-2026-12-21.json",
        "SPYM-2026-12-18.json",
    }
    assert await store_lists(engine, lists, kept) == 0  # the day is on file


def test_a_kept_list_comes_back_as_it_was_taken(tmp_path: Path) -> None:
    kept = Kept(tmp_path)
    assert kept.newest("SPWO", TODAY) is None
    first = DailyList("SPWO", date(2026, 12, 14), [Holding(None, "Shopify Inc", "N/A", 1.06)], 99.9)
    second = DailyList("SPWO", TODAY, [Holding("TSM", "Taiwan Semi", "874039100", 12.6)], 100.0)
    kept.put(first)
    kept.put(second)
    assert kept.newest("SPWO", TODAY) == second
    assert kept.newest("SPWO", date(2026, 12, 20)) == first  # what was known on a past day
    (kept.root / "SPWO-2026-12-21.json").write_text("{cut")
    assert kept.newest("SPWO", TODAY) == first  # one bad file costs itself alone


async def test_a_list_too_old_to_stand_in_does_not_refuse_the_new_one(
    engine: AsyncEngine, tmp_path: Path
) -> None:
    kept = Kept(tmp_path)
    old = [Holding("AAPL", "Apple", "N/A", 1.0)]
    kept.put(DailyList("SPWO", TODAY - timedelta(days=201), old, 100.0))
    lists, problems = await read_lists(houses(WHOLE), engine, TODAY, kept)
    assert problems == [] and "SPWO" in lists


async def test_a_list_not_taken_is_named_and_the_last_one_stands(
    engine: AsyncEngine, tmp_path: Path
) -> None:
    kept, day = Kept(tmp_path), date(2026, 12, 14)
    old = [Holding("AAPL", "Apple", "N/A", 1.0)]
    await store_lists(
        engine,
        {"SPUS": DailyList("SPUS", day, old, 100.0), "UMMA": DailyList("UMMA", day, old, 100.0)},
        kept,
    )
    answers: dict[str, bytes | str | int] = {
        "SPUS": _csv("SPUS", _tickers(200)),  # AAPL is gone: not the same fund's list
        "HLAL": _csv("HLAL", _tickers(200), day="09/18/2026"),
        "SPWO": 403,
        "UMMA": _csv("UMMA", _tickers(80, "C")),  # nor here
        "SPYM": b"PK\x03\x04 cut short",
    }
    lists, problems = await read_lists(houses(answers), engine, TODAY, kept)
    assert lists == {}
    assert [p.split("'")[0] for p in problems] == ["SPUS", "HLAL", "SPWO", "UMMA", "SPYM"]
    assert "its list of 2026-12-14 stands in" in problems[0]
    assert "no list since 2026-09-18" in problems[1]
    assert "its last SEC filing stands in" in problems[2]
    assert "its list of 2026-12-14 stands in" in problems[3]
    assert await store_lists(engine, lists, kept) == 0


async def test_a_house_that_breaks_the_reader_does_not_break_the_screen(
    engine: AsyncEngine, monkeypatch: pytest.MonkeyPatch
) -> None:
    def broken(*_: object) -> Callable[[], None]:
        raise RecursionError("too deep")

    monkeypatch.setattr(fund_lists, "parse_csv", broken)
    monkeypatch.setattr(fund_lists, "parse_spdr", broken)
    lists, problems = await read_lists(
        houses(dict.fromkeys(fund_lists.SOURCES, "x")), engine, TODAY
    )
    assert lists == {} and len(problems) == 5
