"""Whose word the screen takes: who a fund could hold, foreign companies, and old refusals."""

from __future__ import annotations

import json
from datetime import date, timedelta
from pathlib import Path

import pytest
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncEngine

from halal_trader.compliance.aaoifi import ScreenResult
from halal_trader.compliance.boards import Boards, boards_at, boards_today, last_exclusions
from halal_trader.compliance.etf_holdings import HALAL_ETFS, Holding, store
from halal_trader.compliance.fund_lists import DailyList, Kept
from halal_trader.compliance.index_veto import (
    Exclusion,
    IndexView,
    Peer,
    apply_veto,
    full_name_key,
    name_key,
    recall,
    view_of,
    views_at,
)
from tests.test_fund_lists import WHOLE, _csv, _tickers, houses

DAY = date(2026, 12, 21)
HELD = {f"H{i}": 10e9 + i * 1e9 for i in range(40)}  # the size range starts near 17.8B
SPUS = IndexView("SPUS", DAY, frozenset(HELD), frozenset(), DAY)
HLAL = IndexView("HLAL", DAY, frozenset(HELD), frozenset(), DAY)
SP500 = IndexView("SPYM", DAY, frozenset({*HELD, "NVR", "FDS"}), frozenset(), DAY)
WORLD = view_of("SPWO", DAY, DAY, [Holding(None, "Shopify Inc", "N/A", 1.0)], {})


def _passes(**caps: float) -> list[ScreenResult]:
    return [ScreenResult(s, "halal", [], {"market_cap": c}) for s, c in {**HELD, **caps}.items()]


def _by(results: list[ScreenResult]) -> dict[str, ScreenResult]:
    return {r.symbol: r for r in results}


# ── who a fund could hold ─────────────────────────────────────────────


def test_spus_judges_the_sp_500_whatever_the_size_and_nobody_else() -> None:
    results = _passes(FDS=12e9, NVR=19e9, ALAB=60e9)
    by = _by(apply_veto(results, {}, [SPUS], parents={"SPUS": SP500}, as_of=DAY))
    assert by["FDS"].verdict == "not_halal"  # under the size range, and SPUS left it out
    assert "although in the S&P 500" in by["FDS"].reasons[-1]
    assert by["FDS"].reasons[-1].startswith("excluded by SPUS's Shariah index ")
    assert by["NVR"].funds == {"SPUS": "leaves out"}
    assert by["ALAB"].verdict == "halal"  # large, and not a company SPUS can choose
    assert by["ALAB"].funds == {"SPUS": "silent"}
    assert by["H0"].funds == {"SPUS": "holds"}


def test_without_the_sp_500_the_size_range_stands() -> None:
    by = _by(apply_veto(_passes(FDS=12e9, ALAB=60e9), {}, [SPUS]))
    assert (by["FDS"].verdict, by["ALAB"].verdict) == ("halal", "not_halal")


def test_an_old_sp_500_list_says_who_was_in_it_and_not_who_has_joined() -> None:
    # NEWM joined last month and SPUS left it out: a list that could not be read must not pass it.
    results = _passes(FDS=12e9, NEWM=60e9)
    for as_of, verdict in ((DAY + timedelta(days=14), "halal"), (DAY + timedelta(days=15), "no")):
        by = _by(apply_veto(results, {}, [SPUS], parents={"SPUS": SP500}, as_of=as_of))
        assert by["FDS"].verdict == "not_halal"  # a member then: that much it still says
        assert (by["NEWM"].verdict == "halal") is (verdict == "halal")
    assert "within its size range" in by["NEWM"].reasons[-1]
    # A guess fails it that day, and is not noted as something the fund said.
    assert by["NEWM"].funds == {} and by["FDS"].funds == {"SPUS": "leaves out"}


def test_a_company_a_halal_world_fund_holds_is_out_of_both_us_funds_reach() -> None:
    results = _passes(SHOP=145e9)
    alone = _by(apply_veto(results, {"SHOP": "SHOPIFY INC."}, [HLAL]))
    assert alone["SHOP"].verdict == "not_halal"
    by = _by(apply_veto(results, {"SHOP": "SHOPIFY INC."}, [HLAL], abroad=[WORLD]))
    assert by["SHOP"].verdict == "halal"
    assert by["SHOP"].funds == {"SPWO": "holds", "HLAL": "silent"}


def test_a_name_that_is_only_alike_is_not_the_same_company() -> None:
    # UMMA holds Compass Group PLC, the caterer; Compass, Inc. is an estate agent.
    umma = view_of("UMMA", DAY, DAY, [Holding(None, "Compass Group PLC", "N/A", 0.4)], {})
    assert name_key("Compass, Inc.") in umma.names  # to a US fund's own list it would do
    by = _by(apply_veto(_passes(COMP=25e9), {"COMP": "Compass, Inc."}, [HLAL], abroad=[umma]))
    assert by["COMP"].verdict == "not_halal" and by["COMP"].funds == {"HLAL": "leaves out"}
    for listed, filed in (
        ("Waste Connections Inc", "Waste Connections, Inc."),
        ("Canadian Pacific Kansas City Ltd", "CANADIAN PACIFIC KANSAS CITY LTD/CN"),
        ("Ferrari NV", "Ferrari N.V."),
        ("Thomson Reuters Corp", "THOMSON REUTERS CORP /CAN/"),
        ("Imperial Oil Ltd", "Imperial Oil Limited"),
    ):
        assert full_name_key(listed) == full_name_key(filed)
    # A company that files as a foreign one never passes, so a likeness is enough to say it.
    alcon = view_of("UMMA", DAY, DAY, [Holding(None, "Alcon AG", "N/A", 0.4)], {})
    (r,) = apply_veto(
        [ScreenResult("ALC", "doubtful")], {"ALC": "ALCON INC"}, [], abroad=[alcon], foreign={"ALC"}
    )
    assert r.funds == {"UMMA": "holds"}


def test_the_sp_500s_own_list_wins_over_a_world_fund() -> None:
    world = view_of("SPWO", DAY, DAY, [Holding("NVR", "NVR Inc", "N/A", 0.1)], {})
    results = _passes(NVR=19e9)
    by = _by(apply_veto(results, {}, [SPUS], parents={"SPUS": SP500}, abroad=[world], as_of=DAY))
    assert by["NVR"].verdict == "not_halal"
    assert by["NVR"].funds == {"SPWO": "holds", "SPUS": "leaves out"}


def test_an_sp_500_company_is_a_us_one_whatever_world_fund_holds_it() -> None:
    world = view_of("SPWO", DAY, DAY, [Holding("SPM", "Spam Inc", "N/A", 0.1)], {})
    spus = IndexView("SPUS", DAY, frozenset({*HELD, "SPM"}), frozenset(), DAY)
    members = IndexView("SPYM", DAY, frozenset({*HELD, "SPM"}), frozenset(), DAY)
    lists = {"parents": {"SPUS": members}, "abroad": [world], "as_of": DAY}
    by = _by(apply_veto(_passes(SPM=60e9), {}, [spus, HLAL], **lists))  # type: ignore[arg-type]
    assert by["SPM"].verdict == "not_halal"
    assert by["SPM"].funds == {"SPWO": "holds", "SPUS": "holds", "HLAL": "leaves out"}


def test_a_foreign_issuer_was_never_in_a_us_funds_reach() -> None:
    # Toyota is far over HLAL's size range, which says nothing of a company it could not hold.
    (r,) = apply_veto(
        [ScreenResult("TM", "doubtful", ["adr"], {"market_cap": 2.5e12})],
        {},
        [HLAL],
        {s: Peer(c, "") for s, c in HELD.items()},
        foreign={"TM"},
    )
    assert r.funds == {"HLAL": "silent"}


def test_a_held_company_of_unknown_size_does_not_lift_the_range() -> None:
    # HLAL holds H0 to H39 and leaves out EDGE. Two that it holds are foreign, and nobody
    # has opened their reports: without them its range would start above EDGE.
    results = _passes(EDGE=17.8e9)
    assert _by(apply_veto(results, {}, [HLAL]))["EDGE"].verdict == "not_halal"
    away = {"H1", "H2"}
    unread = [
        ScreenResult(r.symbol, "doubtful", ["foreign issuer"], {"market_cap": None})
        if r.symbol in away
        else r
        for r in results
    ]
    assert _by(apply_veto(unread, {}, [HLAL]))["EDGE"].verdict == "halal"
    by = _by(apply_veto(unread, {}, [HLAL], foreign=away))
    assert by["EDGE"].verdict == "not_halal"
    # The same when only EDGE is screened again, beside the day's stored names.
    peers = {r.symbol: Peer(r.metrics["market_cap"] or 0.0, "") for r in unread[:-1]}
    (edge,) = apply_veto([results[-1]], {}, [HLAL], peers)
    assert edge.verdict == "not_halal"


def test_what_each_fund_says_is_noted_whatever_the_verdict() -> None:
    failed = ScreenResult("FDS", "not_halal", ["debt"], {"market_cap": 30e9})
    views = [HLAL, SPUS]
    by = _by(apply_veto([*_passes(), failed], {}, views, parents={"SPUS": SP500}))
    assert by["FDS"].funds == {"HLAL": "leaves out", "SPUS": "leaves out"}
    assert by["FDS"].reasons == ["debt"]  # its own reason stands alone


# ── a refusal outlives the size that let it be said ───────────────────


def test_a_company_left_out_when_it_was_large_stays_doubtful_when_it_shrinks() -> None:
    small = ScreenResult("PINS", "halal", [], {"market_cap": 9e9}, {"HLAL": "silent"})
    no = {"PINS": Exclusion("HLAL", date(2026, 6, 30))}
    (r,) = recall([small], no)
    assert r.verdict == "doubtful"
    assert r.reasons[-1].startswith("once excluded: HLAL's Shariah index left it out on 2026-06-30")
    assert not r.reasons[-1].startswith("excluded by")  # it is not the veto (events/context.py)


@pytest.mark.parametrize("says", ["holds", "leaves out"])
def test_a_fund_that_can_speak_now_is_asked_instead(says: str) -> None:
    judged = ScreenResult("PINS", "halal", [], {}, {"HLAL": says})
    assert recall([judged], {"PINS": Exclusion("HLAL", date(2026, 6, 30))}) == [judged]


async def _screened(
    engine: AsyncEngine, as_of: date, symbol: str, cik: int, reason: str, **funds: str
) -> None:
    metrics = {"funds": funds} if funds else {}  # noted on every row from v16 on
    async with engine.begin() as conn:
        await conn.execute(
            text(
                "INSERT INTO halal_screen_results (as_of, symbol, cik, sic_description, verdict, "
                "reasons, metrics, method, screened_at) VALUES (:a, :s, :c, '', 'not_halal', "
                "CAST(:r AS JSONB), CAST(:m AS JSONB), :v, now())"
            ),
            {
                "a": as_of,
                "s": symbol,
                "c": cik,
                "r": json.dumps([reason]),
                "m": json.dumps(metrics),
                "v": f"aaoifi-sec-v{16 if funds else 15}",
            },
        )


async def test_the_last_refusal_counts_until_a_fund_holds_the_company(engine: AsyncEngine) -> None:
    hlal = "excluded by HLAL's Shariah index (holdings filed 2025-01-24) although within its size "
    size = "excluded by SPUS's Shariah index (holdings filed 2025-01-29) although within its size "
    member = "excluded by SPUS's Shariah index (holdings filed 2026-12-21) although in the S&P 500"
    debt = "interest-bearing debt / market cap 37.4% >= 30%"
    await _screened(engine, date(2024, 3, 31), "SNAP", 1, hlal)
    await _screened(engine, date(2025, 3, 31), "SNAP", 1, hlal)
    await _screened(engine, date(2025, 3, 31), "OLDT", 2, hlal)  # trades as NEWT today
    await _screened(engine, date(2025, 3, 31), "POOL", 3, hlal)
    await _screened(engine, date(2025, 3, 31), "TOST", 4, size)  # SPUS could never hold it
    await _screened(engine, date(2026, 12, 20), "ENPH", 5, member, SPUS="leaves out")
    await _screened(engine, date(2025, 3, 31), "DEBT", 6, debt)
    # Refused, and over a limit of ours as well: that is no reason to forget the refusal.
    await _screened(engine, date(2026, 12, 20), "FLUT", 7, debt, HLAL="leaves out", SPUS="silent")
    await store(
        engine,
        "HLAL",
        date(2025, 10, 29),
        date(2025, 8, 31),
        [Holding("POOL", "Pool Corp", "73278L105", 0.1)],
    )
    ciks = {"SNAP": 1, "NEWT": 2, "POOL": 3, "TOST": 4, "ENPH": 5, "DEBT": 6, "FLUT": 7}
    assert await last_exclusions(engine, DAY, ciks) == {
        "SNAP": Exclusion("HLAL", date(2025, 3, 31)),
        "NEWT": Exclusion("HLAL", date(2025, 3, 31)),
        "ENPH": Exclusion("SPUS", date(2026, 12, 20)),
        "FLUT": Exclusion("HLAL", date(2026, 12, 20)),
    }
    # A screen of a past day knows neither the later refusals nor the later holdings.
    then = await last_exclusions(engine, date(2025, 3, 31), ciks)
    assert then == {"SNAP": Exclusion("HLAL", date(2024, 3, 31))}


async def test_a_refusal_outlives_a_move_to_a_new_registrant(engine: AsyncEngine) -> None:
    hlal = "excluded by HLAL's Shariah index (holdings filed 2026-10-21) although within its size "
    await _screened(engine, date(2026, 6, 30), "XOM", 34088, hlal)  # Exxon Mobil Corp then
    now = {"XOM": 2115436}  # ExxonMobil Holdings since July
    assert await last_exclusions(engine, DAY, now) == {"XOM": Exclusion("HLAL", date(2026, 6, 30))}


async def test_another_companys_holding_does_not_clear_a_refusal(engine: AsyncEngine) -> None:
    hlal = "excluded by HLAL's Shariah index (holdings filed 2026-10-21) although within its size "
    await _screened(engine, date(2026, 6, 30), "IR", 1, hlal)
    await _screened(engine, date(2026, 6, 30), "SMALL", 2, hlal)

    async def held(day: date, *lines: Holding) -> None:
        await store(engine, "HLAL", day, day, lines)

    # IR was Ingersoll-Rand plc until 2020, and that security is Trane's today.
    await held(date(2019, 11, 30), Holding("IR", "Ingersoll-Rand PLC", "G8994E103", 0.2))
    # Nine zeros stand for "no CUSIP": two companies written so are not one.
    await held(date(2023, 5, 31), Holding("SMALL", "Small Inc", "000000000", 0.1))
    await held(
        date(2026, 12, 20),
        Holding("TT", "Trane Technologies PLC", "G8994E103", 0.3),
        Holding("CRH", "CRH PLC", "000000000", 0.3),
    )
    ciks = {"IR": 1, "SMALL": 2}
    assert set(await last_exclusions(engine, DAY, ciks)) == {"IR", "SMALL"}
    # The company's own ticker, on a day it was its own, does.
    await held(date(2026, 12, 21), Holding("IR", "Ingersoll Rand Inc", "45687V106", 0.1))
    assert set(await last_exclusions(engine, DAY, ciks)) == {"SMALL"}


# ── which lists stand on a day ────────────────────────────────────────

_SERIES = {"S000067283": "SPUS", "S000006983": "SPYM", "S000083496": "SPWO", "S000074340": "UMMA"}


class Filings:
    """SEC serving one N-PORT a fund: ``held`` maps a fund to (ticker, name, cusip) lines."""

    def __init__(self, held: dict[str, list[tuple[str, str, str]]], filed: str) -> None:
        self.held, self.filed, self.asked = held, filed, 0

    async def text(self, url: str) -> str | None:
        self.asked += 1
        for series, fund in _SERIES.items():
            if series in url:
                if fund not in self.held:
                    return None
                return (
                    f"<feed><filing-date>{self.filed}</filing-date>"
                    f"<filing-href>https://www.sec.gov/{series}x/i.htm</filing-href></feed>"
                    if "browse-edgar" in url
                    else _nport(series, self.held[fund])
                )
        return None


def _nport(series: str, lines: list[tuple[str, str, str]]) -> str:
    rows = "".join(
        f"<invstOrSec><title>{name}</title><cusip>{cusip}</cusip><assetCat>EC</assetCat>"
        f"<identifiers>{f'<ticker value={chr(34)}{t}{chr(34)}/>' if t else ''}</identifiers>"
        "<pctVal>1</pctVal></invstOrSec>"
        for t, name, cusip in lines
    )
    return f"<doc><seriesId>{series}</seriesId><repPdDate>2026-09-30</repPdDate>{rows}</doc>"


async def test_a_days_boards_come_from_the_houses_and_else_from_the_filings(
    engine: AsyncEngine,
) -> None:
    await store(
        engine,
        "SPUS",
        date(2026, 10, 26),
        date(2026, 8, 31),
        [Holding("AAPL", "Apple Inc", "037833100", 9.0)],
    )
    sec = Filings(
        {
            "SPYM": [("", "Apple Inc", "037833100"), ("", "NVR Inc", "62944T105")],
            "SPWO": [("TSM", "Taiwan Semiconductor", "874039100")],
        },
        "2026-11-25",
    )
    filed = await boards_at(sec, engine, DAY)  # type: ignore[arg-type]
    assert [v.etf for v in filed.funds] == ["SPUS"]
    assert filed.parents["SPUS"].recovered == {"AAPL"}  # no tickers: by CUSIP, or by name
    assert name_key("NVR INC") in filed.parents["SPUS"].names
    assert [v.etf for v in filed.abroad] == ["SPWO"]

    lists = {
        "SPUS": DailyList("SPUS", DAY, [Holding("MSFT", "Microsoft", "N/A", 9.0)], 100.0),
        "SPYM": DailyList("SPYM", DAY, [Holding("MSFT", "MICROSOFT CORP", "N/A", 5.0)], 100.0),
    }
    today = await boards_at(sec, engine, DAY, lists=lists)  # type: ignore[arg-type]
    assert today.funds[0].tickers == {"MSFT"} and today.funds[0].filed == DAY
    assert today.parents["SPUS"].tickers == {"MSFT"}
    assert [v.etf for v in today.abroad] == ["SPWO"]  # its house's list was not taken


async def test_a_world_funds_filing_gives_tickers_of_other_exchanges(engine: AsyncEngine) -> None:
    """UMMA's of October 2026 has SU for Schneider and SAN for Sanofi, SPWO's of December NXT
    for Next, the shop: in New York those are Suncor, a Spanish bank and Nextpower."""
    await _spus_on_file(engine)
    lines = [("SU", "Schneider Electric SE", "N/A"), ("TSM", "Taiwan Semi Co Ltd", "N/A")]
    sec = Filings({"UMMA": lines, "SPWO": [("NXT", "Next PLC", "N/A")]}, "2026-11-25")
    boards = await boards_at(sec, engine, DAY)  # type: ignore[arg-type]
    titles = {"SU": "SUNCOR ENERGY INC", "NXT": "Nextpower Inc.", "TSM": "TAIWAN SEMI CO LTD"}
    results = [ScreenResult(s, "halal", [], {"market_cap": 60e9}) for s in titles]
    by = _by(apply_veto(results, titles, [], abroad=boards.abroad, foreign={"SU", "TSM"}))
    assert by["SU"].funds == {} and by["NXT"].funds == {}
    assert by["TSM"].funds == {"UMMA": "holds"}  # under its own name


async def test_a_filing_not_out_yet_or_too_old_says_nothing(engine: AsyncEngine) -> None:
    await store(
        engine,
        "SPUS",
        date(2026, 10, 26),
        date(2026, 8, 31),
        [Holding("AAPL", "Apple Inc", "037833100", 9.0)],
    )
    late = Filings({"SPYM": [("AAPL", "Apple Inc", "")]}, "2026-12-22")
    assert (await boards_at(late, engine, DAY)).parents == {}  # type: ignore[arg-type]
    old = Filings({"SPYM": [("AAPL", "Apple Inc", "")]}, "2026-05-01")
    assert (await boards_at(old, engine, DAY)).parents == {}  # type: ignore[arg-type]


class Quarters(Filings):
    """SPYM's filings as (filed, period end, the company held), in EDGAR's order."""

    def __init__(self, *quarters: tuple[str, str, str]) -> None:
        super().__init__({}, "")
        self.quarters = quarters

    async def text(self, url: str) -> str | None:
        if "browse-edgar" in url:
            if "S000006983" not in url:
                return None
            return "".join(
                f"<filing-date>{filed}</filing-date>"
                f"<filing-href>https://www.sec.gov/q{n}/i.htm</filing-href>"
                for n, (filed, _, _) in enumerate(self.quarters)
            )
        _, period, ticker = self.quarters[int(url.split("/q")[1][0])]
        return _nport("S000006983", [(ticker, ticker, "")]).replace("2026-09-30", period)


async def _spus_on_file(engine: AsyncEngine) -> None:
    held = [Holding("AAPL", "Apple Inc", "037833100", 9.0)]
    await store(engine, "SPUS", date(2026, 10, 26), date(2026, 8, 31), held)


async def test_an_old_quarter_corrected_late_is_not_the_newest_list(engine: AsyncEngine) -> None:
    await _spus_on_file(engine)
    sec = Quarters(("2026-12-10", "2026-03-31", "OLD"), ("2026-11-25", "2026-09-30", "NEW"))
    boards = await boards_at(sec, engine, DAY)  # type: ignore[arg-type]
    assert boards.parents["SPUS"].tickers == {"NEW"}


async def test_the_last_list_kept_stands_in_for_one_not_taken(
    engine: AsyncEngine, tmp_path: Path
) -> None:
    # SPWO dropped FORN after September: its filing still has it, last week's list does not.
    await _spus_on_file(engine)
    sec = Filings({"SPWO": [("FORN", "Foreign Co", "")], "SPYM": [("AAPL", "Apple", "")]}, "")
    sec.filed = "2026-11-25"
    kept = Kept(tmp_path)
    filed = await boards_at(sec, engine, DAY, kept=kept)  # type: ignore[arg-type]
    assert filed.abroad[0].full_names == {"foreign co"}
    last_week = date(2026, 12, 14)
    kept.put(DailyList("SPWO", last_week, [Holding("TSM", "Taiwan Semi", "N/A", 9.0)], 100.0))
    kept.put(DailyList("SPYM", last_week, [Holding("NEWM", "New Member", "N/A", 1.0)], 100.0))
    boards = await boards_at(sec, engine, DAY, kept=kept)  # type: ignore[arg-type]
    assert boards.abroad[0].tickers == {"TSM"}
    assert (boards.parents["SPUS"].tickers, boards.parents["SPUS"].filed) == ({"NEWM"}, last_week)
    assert boards.as_of == DAY
    # On a day before it was taken, the filing is still what was known.
    then = await boards_at(sec, engine, date(2026, 12, 13), kept=kept)  # type: ignore[arg-type]
    assert then.abroad[0].full_names == {"foreign co"}


async def test_lists_that_cannot_be_kept_still_serve_the_screen_they_were_read_for(
    engine: AsyncEngine, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def full(*_: object) -> int:
        raise OSError("no space left on device")

    monkeypatch.setattr("halal_trader.compliance.boards.store_lists", full)
    names = _tickers(200)
    served = houses({"SPUS": _csv("SPUS", names), "HLAL": _csv("HLAL", names)})
    sec = Filings({}, "2026-10-26")
    boards, problems = await boards_today(sec, served, engine, DAY, Kept(tmp_path))  # type: ignore[arg-type]
    assert [v.etf for v in boards.funds] == ["HLAL", "SPUS"]
    assert "could not be kept" in problems[-1] and "no space left" in problems[-1]


async def test_filings_that_cannot_be_read_do_not_cost_the_days_own_lists(
    engine: AsyncEngine, tmp_path: Path
) -> None:
    class Down(Filings):
        async def text(self, url: str) -> str | None:
            raise RuntimeError("EDGAR says 403")

    names = _tickers(200)
    lists = {"SPYM": WHOLE["SPYM"], "SPWO": WHOLE["SPWO"], "UMMA": WHOLE["UMMA"]}
    served = houses({**lists, "SPUS": _csv("SPUS", names), "HLAL": _csv("HLAL", names)})
    boards, problems = await boards_today(Down({}, ""), served, engine, DAY, Kept(tmp_path))  # type: ignore[arg-type]
    assert [v.etf for v in (*boards.funds, *boards.abroad)] == ["HLAL", "SPUS", "SPWO", "UMMA"]
    assert problems == ["the funds' SEC filings could not be read: RuntimeError('EDGAR says 403')"]


async def test_todays_boards_bring_the_file_up_to_date_and_say_what_failed(
    engine: AsyncEngine, tmp_path: Path
) -> None:
    names = _tickers(200)
    sec = Filings({"SPUS": [("AAPL", "Apple Inc", "037833100")]}, "2026-10-26")
    served = houses({"SPUS": _csv("SPUS", ["AAPL", *names]), "HLAL": _csv("HLAL", names)})
    boards, problems = await boards_today(sec, served, engine, DAY, Kept(tmp_path))  # type: ignore[arg-type]
    assert [(v.etf, v.filed, len(v.tickers)) for v in boards.funds] == [
        ("HLAL", DAY, 200),
        ("SPUS", DAY, 201),
    ]
    assert boards.parents == {} and boards.abroad == ()  # neither a house nor a filing had them
    assert [p.split("'")[0] for p in problems] == ["SPWO", "UMMA", "SPYM"]
    stored = await views_at(engine, DAY)
    assert [(v.etf, v.filed) for v in stored] == [("HLAL", DAY), ("SPUS", DAY)]
    assert [v.filed for v in await views_at(engine, date(2026, 12, 20))] == [date(2026, 10, 26)]


async def test_with_no_halal_fund_on_file_nothing_else_is_asked(engine: AsyncEngine) -> None:
    sec = Filings({}, "2026-11-25")
    assert await boards_at(sec, engine, DAY) == Boards(as_of=DAY)  # type: ignore[arg-type]
    assert sec.asked == 0


# ── the newest day counts, not the newest filing ──────────────────────


async def test_a_late_filing_does_not_displace_a_newer_daily_list(engine: AsyncEngine) -> None:
    async def held(filed: date, period_end: date, ticker: str) -> None:
        await store(engine, "HLAL", filed, period_end, [Holding(ticker, ticker, "N/A", 1.0)])

    await held(date(2026, 10, 21), date(2026, 8, 31), "OCT")
    await held(date(2027, 1, 26), date(2027, 1, 26), "NOW")
    await held(date(2027, 1, 28), date(2026, 11, 30), "NOV")  # filed after it, about before it
    (view,) = await views_at(engine, date(2027, 1, 29))
    assert (view.tickers, view.filed) == ({"NOW"}, date(2027, 1, 26))
    # Both on one day: the house's own list of that day, not the two together.
    await held(date(2027, 1, 28), date(2027, 1, 28), "NEW")
    (view,) = await views_at(engine, date(2027, 1, 29))
    assert (view.tickers, view.period_end) == ({"NEW"}, date(2027, 1, 28))


def test_the_funds_kept_on_file_are_the_two_boards_and_no_other() -> None:
    assert [f.symbol for f in HALAL_ETFS] == ["SPUS", "HLAL"]
