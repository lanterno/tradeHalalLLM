"""Find: the lens rules, the day's table, the shelf, the evenings' record, the routes."""

from __future__ import annotations

import asyncio
import json
from datetime import UTC, date, datetime, timedelta
from types import SimpleNamespace
from typing import Any

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncEngine

from halal_trader.compliance.sectors import SECTORS, company_sector, sector_of
from halal_trader.find import lenses, record, table
from halal_trader.find.lenses import Lens, LensError
from halal_trader.find.shelf import MAX_LENSES, Full, NoLens, Shelf
from halal_trader.market_hours import MARKET_TZ, is_trading_day
from halal_trader.web import app as web_app


def a_row(symbol: str = "AAA", **figures: Any) -> dict[str, Any]:
    return {
        "symbol": symbol,
        "sector": "Semiconductors",
        "grade": "B",
        "grade_use": 0.6,
        "market_cap": 5e9,
        "pe": 20.0,
        "fcf_yield": 0.05,
        "roe": 0.2,
        "gross_margin": 0.5,
        "operating_margin": 0.2,
        "revenue_growth": 0.1,
        "r1y": 0.3,
        "r3m": 0.1,
        "change": 0.01,
        "from_high": -0.05,
        **figures,
    }


# ── the sector a company is compared within ─────────────────────────


@pytest.mark.parametrize(
    ("symbol", "filed", "sector"),
    [
        ("LRCX", "Special Industry Machinery, NEC", "Semiconductors"),
        ("KLAC", "Optical Instruments & Lenses", "Semiconductors"),
        ("QCOM", "Radio & Tv Broadcasting & Communications Equipment", "Semiconductors"),
        ("DHR", "Industrial Instruments For Measurement, Display, and Control", "Healthcare"),
        ("FAST", "Retail-Building Materials, Hardware, Garden Supply", "Industrials"),
        ("AMAT", "Semiconductors & Related Devices", "Semiconductors"),
        ("TMO", "Measuring & Controlling Devices, NEC", "Healthcare"),
        ("lrcx", "Special Industry Machinery, NEC", "Semiconductors"),
    ],
)
def test_a_company_is_compared_with_its_own_kind(symbol: str, filed: str, sector: str) -> None:
    assert company_sector(symbol, filed) == sector
    assert sector in SECTORS


def test_what_the_bot_trades_on_does_not_move() -> None:
    from halal_trader.halal.sector_limits import cap_sector

    filed = "Retail-Building Materials, Hardware, Garden Supply"
    assert sector_of(filed) == cap_sector("FAST", filed) == "Retail"
    measuring = "Measuring & Controlling Devices, NEC"
    assert sector_of(measuring) == "Computer hardware"  # whoever files it
    assert cap_sector("TMO", measuring) == "Healthcare"  # the cap's own table said so already


def test_every_page_shows_one_sector() -> None:
    """The stored sessions hold the filed industry's sector; the page shows the company's."""
    from halal_trader.compliance.sectors import shown_sector
    from halal_trader.portfolio.holdings import sector_values

    filed = "Special Industry Machinery, NEC"
    assert shown_sector("LRCX", sector_of(filed)) == company_sector("LRCX", filed)
    assert shown_sector("AAPL", "Computer hardware") == "Computer hardware"
    held = sector_values({"LRCX": 5.0, "AMAT": 3.0}, {"LRCX": ("halal", filed)})
    assert held[0] == ("Semiconductors", 5.0)


# ── the rules ───────────────────────────────────────────────────────


@pytest.mark.parametrize(
    ("rule", "value", "holds", "fails"),
    [
        ("grade", "B", {"grade": "B"}, {"grade": "C+"}),
        ("sectors", ["Retail"], {"sector": "Retail"}, {}),
        ("size", ["small", "large"], {"market_cap": 1e10}, {"market_cap": 9.9e9}),
        ("pe_max", 25, {"pe": 25.0}, {"pe": 25.1}),
        ("fcf_min", 0, {"fcf_yield": 0.001}, {"fcf_yield": 0.0}),
        ("fcf_min", 0.05, {"fcf_yield": 0.05}, {"fcf_yield": 0.049}),
        ("growth_min", 0, {"revenue_growth": 0.0}, {"revenue_growth": -0.01}),
        ("profitable", True, {"operating_margin": 0.01}, {"operating_margin": 0.0}),
        ("roe_min", 0.15, {"roe": 0.15}, {"roe": 0.14}),
        ("r3m_min", 0, {"r3m": 0.001}, {"r3m": 0.0}),
        ("near_high", 0.1, {"from_high": -0.1}, {"from_high": -0.101}),
        ("below_high", 0.2, {"from_high": -0.2}, {"from_high": -0.199}),
    ],
)
def test_each_rule_at_its_edge(
    rule: str, value: Any, holds: dict[str, Any], fails: dict[str, Any]
) -> None:
    m = lenses.medians([a_row()])
    assert lenses.passes(a_row(**holds), {rule: value}, m)
    assert not lenses.passes(a_row(**fails), {rule: value}, m)


def test_a_missing_figure_never_passes() -> None:
    nothing = dict.fromkeys(lenses.COMPARED) | {"grade": None}
    peers = [a_row(f"P{i}") for i in range(6)]
    m = lenses.medians(peers)
    everything = {k: v[1] for k, v in lenses.RAILS.items()} | dict.fromkeys(lenses.SWITCHES, True)
    for rule, value in ({"grade": "C", "size": ["small"]} | everything).items():
        assert not lenses.passes(a_row(**nothing), {rule: value}, m), rule


def test_a_sector_of_four_has_no_median() -> None:
    four = [a_row(f"P{i}", sector="Autos", pe=float(i + 1)) for i in range(4)]
    five = [a_row(f"Q{i}", pe=float(i + 1)) for i in range(5)]
    m = lenses.medians(four + five)
    assert "Autos" not in m.sector["pe"] and m.sector["pe"]["Semiconductors"] == 3.0
    assert not lenses.passes(four[0], {"pe_sector": True}, m)
    assert lenses.passes(five[1], {"pe_sector": True}, m)
    assert not lenses.passes(five[2], {"pe_sector": True}, m)  # the median itself is not below it


def test_the_comparing_rules_look_the_right_way() -> None:
    rows = [
        a_row(f"P{i}", gross_margin=i / 10, operating_margin=i / 10, r1y=i / 10, pe=float(i))
        for i in range(1, 6)
    ]
    m = lenses.medians(rows)

    def held(rule: str) -> str:
        return "".join(r["symbol"][1] for r in lenses.run(rows, {rule: True}, "market_cap", m))

    assert held("gm_sector") == held("om_sector") == "345"  # at the median or above
    assert held("year_beats") == "45"  # above it
    assert held("pe_sector") == "12"  # below it


@pytest.mark.parametrize(
    ("sort", "first"),
    [
        *[(k, "HIGH") for k in ("fcf_yield", "revenue_growth", "roe", "r1y", "r3m", "change")],
        ("market_cap", "HIGH"),
        *[(k, "LOW") for k in ("pe", "from_high", "grade_use")],
    ],
)
def test_each_sort_puts_the_right_end_first(sort: str, first: str) -> None:
    rows = [a_row("LOW", **{sort: -0.5}), a_row("HIGH", **{sort: 0.5})]
    assert lenses.run(rows, {}, sort, lenses.medians(rows))[0]["symbol"] == first


def test_a_list_is_sorted_with_missing_figures_last_and_ties_by_symbol() -> None:
    rows = [a_row("D", pe=None), a_row("C", pe=9.0), a_row("B", pe=5.0), a_row("A", pe=9.0)]
    m = lenses.medians(rows)
    assert [r["symbol"] for r in lenses.run(rows, {}, "pe", m)] == ["B", "A", "C", "D"]
    assert [r["symbol"] for r in lenses.run(rows, {}, "fcf_yield", m)] == ["A", "B", "C", "D"]


def test_the_lenses_the_server_defines_pass_its_own_check() -> None:
    for lens in lenses.LENSES:
        assert lenses.check_rules(dict(lens.rules)) == dict(lens.rules)
        assert lens.sort in lenses.SORTS


@pytest.mark.parametrize(
    "rules",
    [
        {},
        [],
        None,
        {"grade": "D"},
        {"grade": ["A"]},
        {"sectors": []},
        {"sectors": ["Banks"]},
        {"size": "large"},
        {"pe_sector": False},
        {"pe_sector": 1},
        {"pe_max": True},
        {"pe_max": 3},
        {"pe_max": 20.5},
        {"growth_min": 0.21},
        {"growth_min": float("nan")},
        {"roe_min": "0.1"},
        {"price_min": 5},
    ],
)
def test_rules_outside_the_rails_are_refused(rules: Any) -> None:
    with pytest.raises(LensError):
        lenses.check_rules(rules)


def test_a_name_is_short_plain_text() -> None:
    assert lenses.check_name("  Cheap   and near ") == "Cheap and near"
    assert lenses.check_name("رخيص وقويّ") == "رخيص وقويّ"
    for bad in ("", "   ", None, "x" * 25, "a‮b", "a\x00b"):
        with pytest.raises(LensError):
            lenses.check_name(bad)


# ── the table ───────────────────────────────────────────────────────

MONDAY = date(2026, 12, 21)
FRIDAY = date(2026, 12, 18)
HALAL = {
    "debt_ratio": 0.0,
    "cash_ratio": 0.05,
    "receivables_ratio": 0.0,
    "impure_income_ratio": 0.0,
    "shares_outstanding": 1e8,
    "interest_bearing_debt": 0.0,
}


def sessions_to(end: date, n: int) -> list[date]:
    out: list[date] = []
    d = end
    while len(out) < n:
        if is_trading_day(d):
            out.append(d)
        d -= timedelta(days=1)
    return out[::-1]


def a_raw(
    closes: dict[str, list[float]], *, history: dict[str, dict[date, str]] | None = None
) -> table.Raw:
    days = sessions_to(MONDAY, max(len(c) for c in closes.values()))
    raw = {"revenue": 1e9, "revenue_prior": 8e8, "net_income": 1e8, "filed": "2026-11-01"}
    return table.Raw(
        screens=[FRIDAY, date(2026, 12, 17)],
        history=history or {s: {FRIDAY: "A", date(2026, 12, 17): "B"} for s in closes},
        rows=[
            SimpleNamespace(symbol=s, sic_description="Semiconductors", metrics=HALAL, raw=raw)
            for s in closes
        ],
        closes={s: list(zip(days[-len(c) :], c, strict=True)) for s, c in closes.items()},
        names={s: f"{s} Inc." for s in closes},
    )


def test_a_row_is_measured_at_the_newest_close() -> None:
    year = [100.0] * 188 + [80.0] + [90.0] * 62 + [99.0]  # 252 sessions, 80 a quarter ago
    out = table.make(a_raw({"AAA": year}), [], ["AAA"])
    [s] = out["stocks"]
    assert (out["session"], out["previous"]) == ("2026-12-21", "2026-12-18")
    assert s["close"] == 99.0 and s["change"] == 0.1
    assert s["r3m"] == 0.2375 and s["r1y"] == -0.01 and s["from_high"] == -0.01
    assert s["market_cap"] == 9.9e9 and s["pe"] == 99.0 and s["revenue_growth"] == 0.25
    assert s["history"] == ["A", "B"] and s["name"] == "AAA Inc." and s["filed"] == "2026-11-01"
    assert s["sessions"] == 252 and len(s["year"]) == 51 and len(s["quarter"]) == 64
    assert s["quarter"][0] == 0 and s["year"][0] == table.SCALE  # one scale for both
    assert out["stars"] == ["AAA"]
    json.dumps(out)


def test_the_high_is_the_years_high() -> None:
    old_peak = [500.0] + [100.0] * 251 + [90.0]  # 253 sessions: the peak is over a year ago
    [s] = table.make(a_raw({"AAA": old_peak}), [], [])["stocks"]
    assert s["from_high"] == -0.1


def test_a_split_does_not_make_a_stock_cheap() -> None:
    """The closes on file follow a split at once, the screen's share count a week later."""
    raw = a_raw({"AAA": [10.0, 10.0, 10.0]})  # 100 before a 10:1 split on Monday
    raw.rows[0].metrics = {**HALAL, "price": 100.0}
    [s] = table.make(raw, [], [])["stocks"]
    assert s["close"] == 10.0 and s["pe"] == 100.0 and s["market_cap"] == 1e10
    raw.rows[0].metrics = {**HALAL, "price": 10.4}  # no split: a day's move, or a dividend
    assert table.make(raw, [], [])["stocks"][0]["pe"] == 10.0


def test_a_stock_that_stopped_trading_leaves_the_table() -> None:
    raw = a_raw({s: [10.0] * 30 for s in "ABCDEFGHIJ"})
    raw.closes["A"] = raw.closes["A"][:-5]
    raw.closes["B"] = raw.closes["B"][:-4]
    held = {s["symbol"] for s in table.make(raw, [], [])["stocks"]}
    assert "A" not in held and "B" in held


def test_a_young_listing_has_no_year() -> None:
    [s] = table.make(a_raw({"NEW": [10.0, 11.0, 12.0]}), [], [])["stocks"]
    assert s["r1y"] is None and s["r3m"] is None and s["sessions"] == 3
    assert s["change"] == pytest.approx(0.090909, abs=1e-5)


def test_a_lens_says_who_joined_and_who_left() -> None:
    lens = Lens("own-1", "Up lately", "", {"r3m_min": 0}, "r3m", "", "rose")
    up = [10.0] * 63 + [9.0, 11.0]  # below its quarter ago on Friday, above on Monday
    down = [10.0] * 63 + [11.0, 9.0]
    out = table.make(a_raw({"UP": up, "DOWN": down}), [lens], [])
    [mine] = [x for x in out["lenses"] if x["id"] == "own-1"]
    assert (mine["symbols"], mine["joined"], mine["left"]) == (["UP"], ["UP"], ["DOWN"])
    assert mine["cloth"] == "rose"


def test_a_new_grade_is_news_once() -> None:
    """The screen runs weekly: the days after it, both sessions stand under the same one."""
    lens = Lens("own-1", "Best grade", "", {"grade": "A+"}, "market_cap", "", "rose")
    thursday, week_ago = date(2026, 12, 17), date(2026, 12, 11)

    def joined(screen: date) -> list[str]:
        raw = a_raw({"AAA": [10.0, 10.0]}, history={"AAA": {screen: "A+", week_ago: "A"}})
        raw = table.Raw([screen, week_ago], raw.history, raw.rows, raw.closes, raw.names)
        return next(x for x in table.make(raw, [lens], [])["lenses"] if x["id"] == "own-1")[
            "joined"
        ]

    assert joined(MONDAY) == ["AAA"]  # Friday stood under the week before's
    assert joined(FRIDAY) == joined(thursday) == []


def test_a_stock_newly_halal_has_joined() -> None:
    lens = Lens("own-1", "All", "", {"pe_max": 80}, "pe", "", "rose")
    history = {
        "NEW": {MONDAY: "B", FRIDAY: "not_halal"},
        "OLD": {MONDAY: "B", FRIDAY: "B"},
    }
    raw = a_raw({"NEW": [10.0, 10.0], "OLD": [10.0, 10.0]}, history=history)
    raw = table.Raw([MONDAY, FRIDAY], raw.history, raw.rows, raw.closes, raw.names)
    mine = table.make(raw, [lens], [])["lenses"][-1]
    assert mine["symbols"] == ["NEW", "OLD"] and mine["joined"] == ["NEW"]


def test_the_session_is_one_most_names_have() -> None:
    raw = a_raw({s: [10.0, 11.0] for s in "ABCDE"})
    thin = {s: (rows if s == "A" else rows[:-1]) for s, rows in raw.closes.items()}
    out = table.make(table.Raw(raw.screens, raw.history, raw.rows, thin, raw.names), [], [])
    assert out["session"] == "2026-12-18"
    assert next(s for s in out["stocks"] if s["symbol"] == "A")["close"] == 10.0


def test_a_stock_that_stopped_being_halal_is_said_so() -> None:
    history = {
        "AAA": {FRIDAY: "A", date(2026, 12, 17): "A"},
        "HAL": {FRIDAY: "not_halal", date(2026, 12, 17): "C"},
    }
    out = table.make(a_raw({"AAA": [10.0, 11.0]}, history=history), [], ["HAL"])
    assert out["gone"] == [{"symbol": "HAL", "name": "HAL", "history": ["not_halal", "C"]}]


# ── the shelf ───────────────────────────────────────────────────────

CHEAP = {"name": "Cheap ones", "rules": {"pe_max": 15}, "sort": "pe", "cloth": "teal"}


def test_stars_are_kept_in_order_and_once(tmp_path) -> None:
    shelf = Shelf(tmp_path)
    assert shelf.stars() == []
    shelf.star("MU", True)
    shelf.star("AAPL", True)
    assert shelf.star("MU", True) == ["AAPL", "MU"]
    assert shelf.star("AAPL", False) == ["MU"] == Shelf(tmp_path).stars()


def test_a_lens_is_saved_changed_and_removed(tmp_path) -> None:
    shelf = Shelf(tmp_path)
    before = shelf.version()
    assert shelf.save(CHEAP).id == "own-1"
    assert shelf.version() != before
    changed = shelf.save({**CHEAP, "id": "own-1", "rules": {"pe_max": 10}})
    assert changed.id == "own-1" and [x.rules for x in shelf.own()] == [{"pe_max": 10}]
    shelf.remove("own-1")
    assert shelf.own() == []
    assert shelf.save(CHEAP).id == "own-2"  # an id is never given twice
    for gone in ("own-1", "own-9", "cheap", "../../x"):
        with pytest.raises(NoLens):
            shelf.save({**CHEAP, "id": gone})
        with pytest.raises(NoLens):
            shelf.remove(gone)


def test_two_lenses_never_share_a_name(tmp_path) -> None:
    shelf = Shelf(tmp_path)
    shelf.save(CHEAP)
    for name in ("cheap ONES", "Growing fast"):
        with pytest.raises(LensError, match="another lens"):
            shelf.save({**CHEAP, "name": name})
    shelf.save({**CHEAP, "id": "own-1", "name": "Cheap Ones"})  # its own name is no clash


def test_there_is_room_for_a_dozen(tmp_path) -> None:
    shelf = Shelf(tmp_path)
    for n in range(MAX_LENSES):
        shelf.save({**CHEAP, "name": f"Lens {n}"})
    with pytest.raises(Full):
        shelf.save(CHEAP)


def test_one_bad_file_costs_only_what_it_held(tmp_path) -> None:
    shelf = Shelf(tmp_path)
    shelf.save(CHEAP)
    shelf.save({**CHEAP, "name": "Second"})
    shelf.star("MU", True)
    shelf.keep(FRIDAY, {})
    shelf.keep(MONDAY, {"session": "2026-12-21"})
    (shelf.root / "lenses" / "own-1.json").write_text("")
    (shelf.root / "kept" / "2026-12-18.json").write_text("{")
    (shelf.root / "stars.json").write_text("")
    assert [x.id for x in shelf.own()] == ["own-2"]
    assert shelf.kept(FRIDAY) is None and shelf.kept(MONDAY) == {"session": "2026-12-21"}
    assert shelf.stars() == [] and shelf.star("AAPL", True) == ["AAPL"]
    assert (shelf.root / "stars.unreadable").exists()  # not written over
    rule = {"name": "x", "rules": {"moon": 1}, "sort": "pe", "cloth": "teal"}
    (shelf.root / "lenses" / "own-2.json").write_text(json.dumps(rule))
    assert shelf.own() == []


# ── the evenings and their score ────────────────────────────────────


def an_evening(session: date, first: list[str], halal: list[str], **rules: Any) -> dict[str, Any]:
    return {
        "session": session.isoformat(),
        "screen": session.isoformat(),
        "halal": halal,
        "lenses": {
            "cheap": {
                "name": "Sound and cheap",
                "rules": rules or dict(lenses.BUILT_IN["cheap"].rules),
                "sort": "fcf_yield",
                "count": len(first),
                "first": [{"symbol": s, "value": 0.1} for s in first],
            }
        },
    }


def test_an_evening_is_written_once(tmp_path) -> None:
    shelf = Shelf(tmp_path)
    made = table.make(a_raw({"AAA": [10.0, 11.0]}), [], [])
    kept = record.evening(made)
    assert kept["halal"] == ["AAA"] and set(kept["lenses"]) == set(lenses.BUILT_IN)
    assert shelf.keep(MONDAY, kept)
    assert not shelf.keep(MONDAY, {"other": 1})
    assert shelf.kept(MONDAY) == kept and shelf.kept_days() == [MONDAY]


def test_an_evening_keeps_the_first_ten_of_each_lens() -> None:
    raw = a_raw({f"S{i:02}": [10.0, 10.0 + i] for i in range(15)})
    lens = Lens("own-1", "By the day", "", {"pe_max": 80}, "change", "", "rose")
    kept = record.evening(table.make(raw, [lens], []))["lenses"]["own-1"]
    assert [f["symbol"] for f in kept["first"]] == [f"S{i:02}" for i in range(14, 4, -1)]
    assert kept["count"] == 15 and kept["first"][0]["value"] == 1.4


def test_only_the_newest_closed_session_is_due(tmp_path) -> None:
    shelf = Shelf(tmp_path)

    def at(day: date, hour: int) -> datetime:
        return datetime(day.year, day.month, day.day, hour, 30, tzinfo=MARKET_TZ)

    assert record.due(shelf, at(MONDAY, 11)) == FRIDAY  # Monday is still open
    assert record.due(shelf, at(MONDAY, 17)) == MONDAY
    shelf.keep(MONDAY, {})
    assert record.due(shelf, at(MONDAY, 18)) is None
    assert record.due(shelf, at(date(2026, 12, 25), 18)) == date(2026, 12, 24)  # Christmas


async def _bars(
    engine: AsyncEngine,
    rows: list[tuple[str, date, float]],
    *,
    adjustment: str = "all",
    fetched: datetime | None = None,
) -> None:
    async with engine.begin() as conn:
        for symbol, day, close in rows:
            await conn.execute(
                text(
                    "INSERT INTO daily_bars (symbol, day, adjustment, open, high, low, close, "
                    "volume, fetched_at) VALUES (:s, :d, :a, :c, :c, :c, :c, 1, :f)"
                ),
                {
                    "s": symbol,
                    "d": day,
                    "c": close,
                    "a": adjustment,
                    "f": fetched or datetime(2026, 1, 1, tzinfo=UTC),
                },
            )


async def test_a_lens_is_scored_against_every_halal_name(engine: AsyncEngine, tmp_path) -> None:
    start, month = date(2026, 3, 13), date(2026, 4, 13)
    shelf = Shelf(tmp_path)
    shelf.keep(start, an_evening(start, ["AAA", "GONE"], ["AAA", "GONE", "BBB", "CCC"]))
    await _bars(
        engine,
        [
            *[(s, start, 100.0) for s in ("AAA", "GONE", "BBB", "CCC")],
            ("AAA", month, 130.0),
            ("GONE", date(2026, 3, 20), 90.0),  # stopped trading: its last close stands
            ("BBB", month, 100.0),
            ("CCC", month, 100.0),
        ],
    )
    # as traded, not adjusted: never what a return is measured on
    await _bars(engine, [("AAA", month, 5.0), ("AAA", start, 5.0)], adjustment="raw")
    out = await record.build(engine, shelf, today=date(2026, 4, 20))
    cheap = next(x for x in out["lenses"] if x["id"] == "cheap")
    # the two: +30% and -10%, a mean of 10%; the four: a mean of 5%
    assert cheap["checks"][0] == {
        "months": 1,
        "first_on": "2026-04-13",
        "evenings": 1,
        "ahead": 1,
        "mean": 0.05,
    }
    assert cheap["checks"][1]["evenings"] == 0 and cheap["checks"][1]["mean"] is None
    assert cheap["evenings"] == 1 and out["since"] == "2026-03-13"
    assert next(x for x in out["lenses"] if x["id"] == "dip")["checks"][0]["first_on"] is None


async def test_a_lens_given_other_rules_starts_its_record_again(
    engine: AsyncEngine, tmp_path
) -> None:
    start, month = date(2026, 3, 13), date(2026, 4, 13)
    shelf = Shelf(tmp_path)
    shelf.keep(start, an_evening(start, ["AAA"], ["AAA", "BBB"], pe_max=10))
    await _bars(engine, [(s, d, 100.0) for s in ("AAA", "BBB") for d in (start, month)])
    out = await record.build(engine, shelf, today=date(2026, 4, 20))
    cheap = next(x for x in out["lenses"] if x["id"] == "cheap")
    assert cheap["evenings"] == 0 and cheap["checks"][0]["evenings"] == 0


def test_the_record_is_the_newest_unbroken_run() -> None:
    lens = lenses.BUILT_IN["cheap"]
    days = [date(2026, 3, d) for d in (9, 10, 11, 12)]
    same = [an_evening(d, ["AAA"], ["AAA"]) for d in days]
    assert len(record._run(same, lens)) == 4
    same[1]["lenses"]["cheap"]["sort"] = "pe"  # another order is another ten
    assert [e["session"] for e in record._run(same, lens)] == ["2026-03-11", "2026-03-12"]
    same[3]["lenses"]["cheap"]["rules"] = {"pe_max": 9}
    assert record._run(same, lens) == []


async def test_a_check_waits_for_its_bars(engine: AsyncEngine, tmp_path) -> None:
    start = date(2026, 3, 13)
    shelf = Shelf(tmp_path)
    shelf.keep(start, an_evening(start, ["AAA"], ["AAA"]))
    await _bars(engine, [("AAA", start, 100.0), ("AAA", date(2026, 4, 1), 120.0)])
    out = await record.build(engine, shelf, today=date(2026, 4, 20))
    assert out["lenses"][0]["checks"][0]["evenings"] == 0


async def _screened(
    engine: AsyncEngine, day: date, symbols: list[str], *, verdict: str = "halal"
) -> None:
    async with engine.begin() as conn:
        for s in symbols:
            await conn.execute(
                text(
                    "INSERT INTO halal_screen_results (as_of, symbol, sic_description, verdict, "
                    "reasons, metrics, method, screened_at) VALUES (:d, :s, 'Semiconductors', "
                    ":v, '[]', CAST(:m AS JSONB), 'test', now())"
                ),
                {"d": day, "s": s, "m": json.dumps(HALAL), "v": verdict},
            )


async def test_the_evening_waits_for_the_sessions_closes(engine: AsyncEngine, tmp_path) -> None:
    shelf = Shelf(tmp_path)
    now = datetime(2026, 12, 21, 18, 0, tzinfo=MARKET_TZ)
    await _screened(engine, FRIDAY, ["AAA", "BBB"])
    await _bars(engine, [("AAA", FRIDAY, 10.0), ("BBB", FRIDAY, 10.0)])
    assert await record.keep(engine, shelf, now) is None and shelf.kept_days() == []
    arrived = datetime(2026, 12, 21, 17, 50, tzinfo=MARKET_TZ)
    await _bars(engine, [("AAA", MONDAY, 11.0), ("BBB", MONDAY, 9.0)], fetched=arrived)
    assert await record.keep(engine, shelf, now) is None  # still being written, perhaps
    now += timedelta(minutes=20)
    assert await record.keep(engine, shelf, now) == MONDAY
    kept = shelf.kept(MONDAY)
    assert kept["halal"] == ["AAA", "BBB"] and kept["screen"] == "2026-12-18"
    assert await record.keep(engine, shelf, now) is None


async def test_an_evening_knows_nothing_of_the_days_after(engine: AsyncEngine, tmp_path) -> None:
    """Kept late (the process was down until the next morning), it is still that evening's."""
    shelf = Shelf(tmp_path)
    await _screened(engine, FRIDAY, ["AAA", "BBB"])
    await _screened(engine, FRIDAY, ["NOT"], verdict="not_halal")
    names = ("AAA", "BBB", "NOT")
    await _bars(engine, [(s, d, 10.0) for s in names for d in (FRIDAY, MONDAY)])
    await _bars(engine, [(s, MONDAY, 99.0) for s in names], adjustment="raw")
    tuesday = date(2026, 12, 22)
    await _bars(engine, [(s, tuesday, 50.0) for s in names])
    await _screened(engine, tuesday, ["AAA"])
    now = datetime(2026, 12, 22, 9, 0, tzinfo=MARKET_TZ)  # before Tuesday's close
    assert await record.keep(engine, shelf, now) == MONDAY
    kept = shelf.kept(MONDAY)
    assert kept["halal"] == ["AAA", "BBB"] and kept["screen"] == "2026-12-18"
    made = await table.build(engine, shelf, today=MONDAY)
    assert {s["close"] for s in made["stocks"]} == {10.0}


# ── the routes ──────────────────────────────────────────────────────


@pytest.fixture
def client(database_url, tmp_path, monkeypatch):
    monkeypatch.setenv("LOG_DIR", str(tmp_path / "logs"))
    monkeypatch.setenv("DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv("WEB_API_TOKEN", "find-test-token")
    from halal_trader import config

    monkeypatch.setattr(config, "_settings", None)
    with TestClient(web_app.create_app()) as c:
        c.headers["X-Trader-Token"] = "find-test-token"
        yield c
    config._settings = None


async def test_find_answers_from_the_database(engine: AsyncEngine, client) -> None:
    await _screened(engine, FRIDAY, ["AAA"])
    await _bars(engine, [("AAA", FRIDAY, 10.0), ("AAA", MONDAY, 11.0)])
    body = client.get("/api/market/find").json()
    assert body["session"] == "2026-12-21" and [s["symbol"] for s in body["stocks"]] == ["AAA"]
    assert client.post("/api/market/find/star", json={"symbol": "AAA", "on": True}).json() == {
        "stars": ["AAA"]
    }
    assert client.get("/api/market/find").json()["stars"] == ["AAA"]  # not the table kept before
    made = client.post("/api/market/find/lens", json=CHEAP)
    assert made.status_code == 201 and made.json()["id"] == "own-1"
    again = client.post("/api/market/find/lens", json={**CHEAP, "id": "own-1", "cloth": "rose"})
    assert again.status_code == 200
    mine = client.get("/api/market/find").json()["lenses"][-1]
    assert (mine["id"], mine["cloth"]) == ("own-1", "rose")
    assert client.post("/api/market/find/lens/own-1/remove", json={}).json() == {"removed": "own-1"}
    assert len(client.get("/api/market/find").json()["lenses"]) == len(lenses.LENSES)
    assert client.get("/api/market/find/record").json()["evenings"] == 0


def test_the_evenings_keeper_runs_with_the_web(client) -> None:
    loop = client.portal.call(asyncio.all_tasks)
    assert "find-nightly" in {t.get_name() for t in loop}


def test_find_says_so_when_there_is_no_screen(client) -> None:
    assert "unavailable" in client.get("/api/market/find").json()


def test_what_a_phone_may_not_send(client) -> None:
    star, lens = "/api/market/find/star", "/api/market/find/lens"
    for bad in ({}, {"symbol": "mu", "on": True}, {"symbol": "MU", "on": "yes"}, {"symbol": 3}):
        assert client.post(star, json=bad).status_code == 422
    assert client.post(lens, json={**CHEAP, "rules": {"pe_max": 1}}).status_code == 422
    assert client.post(lens, json={**CHEAP, "id": "own-7"}).status_code == 404
    assert client.post(lens + "/own-7/remove", json={}).status_code == 404
    assert client.post(lens, json=[1]).status_code == 400
    for odd in (
        {"sort": []},
        {"cloth": {}},
        {"rules": {"pe_max": 10**400}},
        {"rules": {"grade": []}},
    ):
        assert client.post(lens, json={**CHEAP, **odd}).status_code == 422
    assert client.post(lens, json={**CHEAP, "id": []}).status_code == 404
    del client.headers["X-Trader-Token"]
    for path in (star, lens, lens + "/own-1/remove"):
        assert client.post(path, json=CHEAP).status_code == 401


def test_no_order_path_is_reachable_from_find() -> None:
    import pathlib

    import halal_trader.find as pkg

    forbidden = ("halal_trader.trading", "halal_trader.execution", "halal_trader.mcp", "agent.desk")
    for path in pathlib.Path(pkg.__file__).parent.glob("*.py"):
        source = path.read_text()
        for name in forbidden:
            assert name not in source, f"{path.name} imports {name}"
