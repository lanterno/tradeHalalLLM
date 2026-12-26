"""The rule lab: stored sessions, the rule shapes, the engine, the record, the routes."""

from __future__ import annotations

from datetime import UTC, date, datetime, timedelta

import numpy as np
import pytest
from fastapi.testclient import TestClient

from halal_trader.lab import book, engine, opening, rules, store, writer
from halal_trader.market_hours import MARKET_TZ
from halal_trader.web import app as web_app

DAY = date(2026, 12, 18)
NAN = float("nan")


def flat(price: float, volume: float = 100_000.0) -> np.ndarray:
    """A session that never moves from ``price``."""
    bars = np.empty((store.BARS, 5), dtype=np.float32)
    bars[:] = (price, price, price, price, volume)
    return bars


def rising(start: float, end: float, volume: float = 100_000.0) -> np.ndarray:
    """A session moving evenly from ``start`` to ``end``, each bar opening at the last close."""
    closes = np.linspace(start, end, store.BARS + 1)
    bars = np.empty((store.BARS, 5), dtype=np.float32)
    for k in range(store.BARS):
        o, c = closes[k], closes[k + 1]
        bars[k] = (o, max(o, c), min(o, c), c, volume)
    return bars


def a_day(names: dict[str, tuple[float, np.ndarray]], **extra: object) -> store.Day:
    """A session from {symbol: (previous close, bars)}; the rest blank or as given."""
    symbols = sorted(names)
    n = len(symbols)
    fields: dict[str, object] = {
        "day": DAY,
        "symbols": symbols,
        "sectors": ["Software & internet"] * n,
        "grades": ["A"] * n,
        "prev": np.array([names[s][0] for s in symbols]),
        "bars": np.stack([names[s][1] for s in symbols]),
        "news": np.full(n, NAN),
        "atr": np.full(n, NAN),
        "volume": np.full(n, NAN),
        "first": np.full(n, NAN),
        "usual": np.full((n, store.BARS), NAN, dtype=np.float32),
    }
    fields.update(extra)
    return store.Day(**fields)  # type: ignore[arg-type]


# ── the stored sessions ─────────────────────────────────────────────


def test_alpaca_bars_land_in_their_five_minute_slot() -> None:
    at = datetime(2026, 12, 18, 9, 35, tzinfo=MARKET_TZ).astimezone(UTC)
    raw = [
        {"t": at.isoformat().replace("+00:00", "Z"), "o": 10, "h": 11, "l": 9, "c": 10.5, "v": 7},
        {"t": "2026-12-18T13:00:00Z", "o": 1, "c": 1, "v": 1},  # 08:00, before the open
    ]
    bars = store.bars_array(raw)
    assert bars[1].tolist() == [10, 11, 9, 10.5, 7]
    assert np.isnan(bars[0, store.C]) and np.isnan(bars[2, store.C])


def test_a_session_comes_back_from_its_file_as_it_went_in(tmp_path) -> None:
    d = a_day({"AAA": (10.0, flat(10.0)), "BBB": (20.0, rising(20.0, 22.0))})
    store.save(tmp_path, d)
    back = store.load(store.days(tmp_path)[0])
    assert back.day == DAY and back.symbols == ["AAA", "BBB"]
    assert np.array_equal(back.bars, d.bars)
    assert back.grades == ["A", "A"]


def test_history_needs_fourteen_sessions_before_it_gives_a_range() -> None:
    h = store.History()
    for _ in range(13):
        h.add("AAA", rising(10.0, 11.0), 10.0)
    atr, *_ = h.before(["AAA"])
    assert np.isnan(atr[0])
    h.add("AAA", rising(10.0, 11.0), 10.0)
    atr, vol, first, usual = h.before(["AAA"])
    assert atr[0] == pytest.approx(1.0, rel=1e-5)
    assert vol[0] == pytest.approx(100_000.0 * store.BARS)
    assert np.isnan(usual[0, 0])  # the usual volume wants twenty


def test_news_counts_from_the_close_before() -> None:
    prev = date(2026, 12, 17)
    rows = [
        ("AAA", datetime(2026, 12, 17, 15, 0, tzinfo=MARKET_TZ)),  # before the close: not counted
        ("AAA", datetime(2026, 12, 18, 9, 40, tzinfo=MARKET_TZ)),
        ("BBB", datetime(2026, 12, 18, 7, 0, tzinfo=MARKET_TZ)),  # before the open
    ]
    got = store.news_minutes(rows, DAY, prev)
    assert got["AAA"] == pytest.approx(10.0)
    assert got["BBB"] < 0


# ── a rule's shape ──────────────────────────────────────────────────


def test_a_rule_takes_only_the_listed_choices() -> None:
    rule = rules.check({"rank_by": "gap", "buy_at": "10:00", "top": 2, "filters": ["news"]})
    assert (rule.rank_by, rule.buy_at, rule.top, rule.filters) == ("gap", "10:00", 2, ("news",))
    for bad in (
        {"top": 4},
        {"buy_at": "09:31"},
        {"rank_by": "__import__"},
        {"filters": ["anything"]},
        {"filters": "news"},
        {"stop": 0.5},
        {"top": 2.0},  # == 2, and would break a slice
        {"top": True},
        {"stop": False},
        {"buy_at": 950},
        {"buy_at": "11:00", "sell_at": "10:30"},
    ):
        with pytest.raises(rules.RuleError):
            rules.check(bad)


def test_a_whole_stop_is_a_stop() -> None:
    assert rules.check({"stop": 0}).stop == 0.0


def test_paper_starts_at_the_first_open_after_the_rule_was_written() -> None:
    def written(at: str) -> date:
        return book.first_paper(rules.Rule(id="r-1", title="", registered_at=at))

    assert written("2026-12-17T14:00:00+00:00") == date(2026, 12, 17)  # 09:00 New York
    assert written("2026-12-17T15:00:00+00:00") == date(2026, 12, 18)  # 10:00: after the open
    assert written("2026-12-20T00:00:00+00:00") == date(2026, 12, 20)  # Saturday evening there


def test_one_broken_rule_does_not_keep_the_others_off_paper(tmp_path, monkeypatch) -> None:
    _store_days(tmp_path, [date(2026, 12, 18)])
    for rid in ("aaa", "bbb"):
        rules.save(
            tmp_path, rules.Rule(id=rid, title="", top=1, registered_at="2026-12-01T00:00:00+00:00")
        )
    real = engine.evaluate

    def flaky(rule, d):
        if rule.id == "aaa":
            raise RuntimeError("broken")
        return real(rule, d)

    monkeypatch.setattr(engine, "evaluate", flaky)
    assert book.paper(tmp_path, date(2026, 12, 18)) == 1
    assert "2026-12-18" in rules.results(tmp_path, "bbb")["paper"]


def test_rules_are_numbered_in_turn_and_kept(tmp_path) -> None:
    first = rules.save(tmp_path, rules.check({}))
    second = rules.save(tmp_path, rules.check({"title": "  Mine  "}))
    assert (first.id, first.title) == ("rule-1", "Rule 1")
    assert (second.id, second.title) == ("rule-2", "Mine")
    assert [r.id for r in rules.all_rules(tmp_path)] == ["rule-1", "rule-2"]
    assert rules.load(tmp_path, "rule-2") == second
    assert rules.load(tmp_path, "../etc") is None


# ── the engine ──────────────────────────────────────────────────────


def test_a_rank_rule_buys_the_top_gainers_and_sells_at_its_time() -> None:
    d = a_day(
        {
            "UP": (10.0, rising(11.0, 13.0, volume=1e6)),  # biggest gain
            "MID": (10.0, rising(10.5, 11.0, volume=1e6)),
            "DOWN": (10.0, rising(9.5, 9.0, volume=1e6)),
        }
    )
    rule = rules.check({"top": 2, "buy_at": "09:50", "sell_at": "12:00"})
    r = engine.rank(rule, d)
    assert r is not None
    assert [p.symbol for p in r.picks] == ["UP", "MID"]
    up = r.picks[0]
    b, s = engine.bar_of("09:50"), engine.bar_of("12:00")
    assert up.entry == pytest.approx(float(d.bars[2, b, store.O]))
    assert up.exit == pytest.approx(float(d.bars[2, s - 1, store.C]))
    assert up.net == pytest.approx(up.gross - 2 * up.cost)
    assert r.net == pytest.approx((r.picks[0].net + r.picks[1].net) / 2)


def test_too_few_names_is_no_session_and_the_floor_drops_the_small() -> None:
    d = a_day({"PENNY": (2.0, rising(2.2, 2.6, volume=1e7)), "BIG": (50.0, flat(51.0, 1e6))})
    assert engine.rank(rules.check({"top": 2}), d) is None
    picked = engine.rank(rules.check({"top": 1}), d)
    assert picked is not None and picked.picks[0].symbol == "BIG"
    unfloored = engine.rank(rules.check({"top": 2, "filters": []}), d)
    assert unfloored is not None and unfloored.picks[0].symbol == "PENNY"


def test_a_stop_sells_where_the_price_first_reaches_it() -> None:
    bars = flat(20.0, 1e6)
    k = engine.bar_of("10:30")
    bars[k] = (20.0, 20.0, 18.0, 18.5, 1e6)  # a bar that falls 10%
    d = a_day({"AAA": (19.0, bars)})
    r = engine.rank(rules.check({"top": 1, "stop": 0.05}), d)
    assert r is not None
    (p,) = r.picks
    assert p.stopped and p.exit == pytest.approx(19.0)
    loose = engine.rank(rules.check({"top": 1}), d)
    assert loose is not None and not loose.picks[0].stopped


def test_filters_keep_tech_news_and_grade() -> None:
    d = a_day(
        {"NEWS": (10.0, flat(10.5, 1e6)), "QUIET": (10.0, flat(11.0, 1e6))},
        news=np.array([15.0, NAN]),
        sectors=["Retail", "Semiconductors"],
        grades=["B", "A+"],
    )
    with_news = engine.rank(rules.check({"top": 1, "filters": ["news"]}), d)
    assert with_news is not None and with_news.picks[0].symbol == "NEWS"
    tech = engine.rank(rules.check({"top": 1, "filters": ["tech"]}), d)
    assert tech is not None and tech.picks[0].symbol == "QUIET"
    assert engine.rank(rules.check({"top": 2, "min_grade": "A"}), d) is None
    graded = engine.rank(rules.check({"top": 1, "min_grade": "A"}), d)
    assert graded is not None and graded.picks[0].symbol == "QUIET"


def test_the_breakout_buys_a_break_of_the_first_range_on_a_twenty_slot_account() -> None:
    bars = flat(30.0, 2e6)
    bars[0] = (29.0, 30.0, 28.5, 29.8, 4e6)  # a green first bar, twice its usual volume
    bars[3] = (30.0, 31.0, 30.0, 31.0, 2e6)  # breaks 30.0
    bars[4:, :4] = 31.0
    d = a_day(
        {"HOT": (29.0, bars), "COLD": (29.0, flat(29.0, 2e6))},
        atr=np.array([1.0, 1.0]),
        volume=np.array([5e6, 5e6]),
        first=np.array([5e6, 2e6]),
    )
    rule = rules.Rule(id="opening-breakout", title="", kind="breakout")
    r = engine.breakout(rule, d)
    (p,) = r.picks
    assert (p.symbol, p.entry, p.exit, p.stopped) == ("HOT", 30.0, 31.0, False)
    assert r.net == pytest.approx(p.net / engine.IN_PLAY)


# ── the record ──────────────────────────────────────────────────────


def _store_days(tmp_path, days: list[date]) -> None:
    for day in days:
        d = a_day({"AAA": (10.0, rising(10.0, 11.0, 1e6)), "BBB": (10.0, flat(10.2, 1e6))})
        store.save(tmp_path, store.Day(**{**d.__dict__, "day": day}))


def test_a_rule_is_tested_on_the_days_before_it_and_on_paper_after(tmp_path) -> None:
    days = [date(2026, 12, 14) + timedelta(days=i) for i in range(5)]
    _store_days(tmp_path, days)
    rule = rules.save(
        tmp_path, rules.Rule(id="", title="", top=1, registered_at="2026-12-17T10:00:00+00:00")
    )
    kept = book.test(tmp_path, rule)
    assert sorted(kept["backtest"]) == ["2026-12-14", "2026-12-15", "2026-12-16"]
    # written at 05:00 New York: that day's session is its first on paper
    assert book.paper(tmp_path, date(2026, 12, 17)) == 1
    assert book.paper(tmp_path, date(2026, 12, 18)) == 1
    page = book.page(tmp_path, rule)
    assert [c["paper"] for c in page["curve"]] == [False, False, False, True, True]
    assert page["windows"]["3y"]["sessions"] == 3
    assert page["paper"]["sessions"] == 2
    assert page["recent"][0]["day"] == "2026-12-18" and page["recent"][0]["paper"]


def test_a_summary_compounds_a_thousand_dollars() -> None:
    s = book.summarise([0.1, -0.1])
    assert s["grown"] == pytest.approx(990.0)
    assert s["hit"] == 0.5 and s["sessions"] == 2
    assert book.summarise([])["mean"] is None


# ── the opening page and the night ──────────────────────────────────


def test_the_opening_lists_gainers_losers_and_names_in_play() -> None:
    d = a_day(
        {
            "UP": (10.0, rising(10.4, 12.0, 1e6)),
            "DOWN": (10.0, rising(9.8, 9.0, 1e6)),
            "TINY": (1.0, rising(1.0, 2.0, 1e6)),  # under $5: off every list
        },
        first=np.array([5e5, 5e5, 5e5]),
    )
    got = opening.lists(d, engine.bar_of("10:00"))
    assert [r["symbol"] for r in got["gainers"]] == ["UP"]
    assert [r["symbol"] for r in got["losers"]] == ["DOWN"]
    up = got["gainers"][0]
    assert up["gap"] == pytest.approx(0.04, abs=1e-4)
    assert up["first_vs_usual"] == pytest.approx(2.0)
    assert len(up["closes"]) == engine.bar_of("10:00")


def test_the_night_waits_for_the_backfill_and_then_catches_up(tmp_path) -> None:
    evening = datetime(2026, 12, 18, 16, 30, tzinfo=MARKET_TZ)
    assert writer.due(tmp_path, evening) == []
    _store_days(tmp_path, [date(2021, 11, 15)])  # the backfill has begun, years back
    assert writer.due(tmp_path, evening) == []
    _store_days(tmp_path, [date(2026, 12, 16)])
    assert writer.due(tmp_path, evening) == [date(2026, 12, 17), date(2026, 12, 18)]
    before = datetime(2026, 12, 18, 16, 10, tzinfo=MARKET_TZ)  # inside the delay
    assert writer.due(tmp_path, before) == [date(2026, 12, 17)]


async def test_a_stored_half_day_ends_at_its_own_close(tmp_path) -> None:
    _store_days(tmp_path, [date(2026, 12, 23), date(2026, 12, 24)])
    now = datetime(2026, 12, 26, 12, 0, tzinfo=MARKET_TZ)
    got = await opening.build(None, None, tmp_path, now=now)  # type: ignore[arg-type]
    assert (got["session"], got["as_of"]) == ("2026-12-24", "2026-12-24T18:00:00+00:00")


def test_the_opening_shows_the_companys_own_sector() -> None:
    d = a_day({"LRCX": (10.0, rising(10.0, 11.0, 1e6))})
    row = opening.name_view(d, 0, store.BARS)
    assert row is not None and row["sector"] == "Semiconductors"
    assert d.sectors[0] != row["sector"]  # what the rules filter on has not moved


def test_picks_wait_for_their_buy_time(tmp_path) -> None:
    rules.save(tmp_path, rules.Rule(id="late", title="Late", buy_at="11:00", top=1))
    d = a_day({"AAA": (10.0, rising(10.0, 11.0, 1e6))})
    (waiting,) = opening.picks_today(tmp_path, d, engine.bar_of("10:00"))
    assert waiting["waits_for"] == "11:00" and waiting["picks"] == []
    (done,) = opening.picks_today(tmp_path, d, store.BARS)
    assert done["picks"][0]["symbol"] == "AAA"


# ── the routes ──────────────────────────────────────────────────────


@pytest.fixture
def client(database_url, tmp_path, monkeypatch):
    monkeypatch.setenv("LOG_DIR", str(tmp_path / "logs"))
    monkeypatch.setenv("DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv("WEB_API_TOKEN", "lab-test-token")
    from halal_trader import config

    monkeypatch.setattr(config, "_settings", None)
    with TestClient(web_app.create_app()) as c:
        c.headers["X-Trader-Token"] = "lab-test-token"
        yield c
    config._settings = None


def test_a_rule_is_written_down_and_listed(client) -> None:
    got = client.post("/api/market/lab", json={"rank_by": "gap", "top": 2})
    assert got.status_code == 201
    assert got.json()["id"] == "rule-1"
    listed = client.get("/api/market/lab").json()
    assert [r["id"] for r in listed["rules"]] == ["rule-1"]
    client.post("/api/market/lab", json={"top": 1})
    assert [r["id"] for r in client.get("/api/market/lab").json()["rules"]] == ["rule-2", "rule-1"]
    assert listed["choices"]["top"] == [1, 2, 3, 5, 10]
    assert client.get("/api/market/lab/rule-1").json()["rule"]["rank_by"] == "gap"
    assert client.get("/api/market/lab/rule-9").status_code == 404


def test_a_rule_outside_the_lists_is_refused(client) -> None:
    assert client.post("/api/market/lab", json={"top": 7}).status_code == 422
    json_type = {"Content-Type": "application/json"}
    assert client.post("/api/market/lab", content=b"not json", headers=json_type).status_code == 400
    assert client.post("/api/market/lab", json=[1]).status_code == 400
    form = client.post("/api/market/lab", content=b"top=3", headers={"Content-Type": "text/plain"})
    assert form.status_code == 415
    away = client.post("/api/market/lab", json={}, headers={"Sec-Fetch-Site": "cross-site"})
    assert away.status_code == 403
    long = client.post("/api/market/lab", json={"title": "x" * 5000})
    assert long.status_code == 413


def test_writing_a_rule_needs_the_token(client) -> None:
    del client.headers["X-Trader-Token"]
    assert client.post("/api/market/lab", json={}).status_code == 401


def test_at_most_twenty_rules_a_day(client) -> None:
    from halal_trader.web.routes import lab as lab_routes

    for _ in range(lab_routes.RULES_A_DAY):
        assert client.post("/api/market/lab", json={}).status_code == 201
    assert client.post("/api/market/lab", json={}).status_code == 429


def test_the_opening_says_so_when_nothing_is_stored(client) -> None:
    body = client.get("/api/market/opening").json()
    assert "unavailable" in body


def test_no_order_path_is_reachable_from_the_lab() -> None:
    """The lab reads and records; it imports nothing that can place an order."""
    import pathlib

    import halal_trader.lab as lab_pkg

    forbidden = ("halal_trader.trading", "halal_trader.execution", "halal_trader.mcp", "agent.desk")
    for path in pathlib.Path(lab_pkg.__file__).parent.glob("*.py"):
        source = path.read_text()
        for name in forbidden:
            assert name not in source, f"{path.name} imports {name}"


# ── half days ───────────────────────────────────────────────────────

HALF = date(2026, 12, 24)


async def test_a_half_day_is_read_to_its_own_close(engine, monkeypatch) -> None:
    asked: list[datetime] = []

    class Market:
        async def daily_bars(self, *a, **k):
            return []

        async def minute_bars_many(self, symbols, *, end, **k):
            asked.append(end)
            return {}

    for day in (HALF, DAY):
        await writer.read_session(engine, Market(), day, {"AAA": ("x", "A")}, store.History())
    # Alpaca includes the bar that starts at the end: 13:00 on a half day is past the close.
    assert [t.astimezone(MARKET_TZ).strftime("%H:%M:%S") for t in asked] == ["12:59:59", "15:59:59"]


def _with_history(tmp_path, late: float) -> list[date]:
    """Sessions to 31 December as the writer stores them, the half day of the 24th
    carrying one bar after its close at ``late``."""
    every = (date(2026, 11, 2) + timedelta(days=k) for k in range(60))
    days = [d for d in every if writer.is_trading_day(d) and d != date(2026, 11, 27)]
    history = store.History()
    for d in days:
        bars = rising(10.0, 11.0)
        if d == HALF:
            bars[42:] = NAN
            if late:
                bars[43] = (late, late, late, late, 5_000_000.0)
        made = store.make_day(d, {"AAA": ("x", "A", 10.0, bars)}, {}, history)
        store.save(tmp_path, made)
        history.feed(made)
    return days


def test_the_stored_half_days_are_cut_and_what_later_days_carry_with_them(tmp_path) -> None:
    dirty, clean = tmp_path / "dirty", tmp_path / "clean"
    days = _with_history(dirty, late=20.0)
    _with_history(clean, late=0.0)
    assert writer.trim_half_days(dirty) == [HALF]
    assert days[-1] > HALF
    for a, b in zip(store.days(dirty), store.days(clean), strict=True):
        x, y = store.load(a), store.load(b)
        assert np.array_equal(x.bars, y.bars, equal_nan=True), a.name
        for field in ("atr", "volume", "first", "usual"):
            np.testing.assert_allclose(getattr(x, field), getattr(y, field), rtol=1e-5)
    writer.trim_done(dirty)
    assert writer.trim_half_days(dirty) == []  # once
    assert not (dirty / "lab" / "days.trimmed").exists()


def test_a_trim_cut_short_in_the_move_is_finished_by_the_next(tmp_path, monkeypatch) -> None:
    _with_history(tmp_path, late=20.0)
    real, moved = writer.Path.replace, []

    def dies(self, target):
        if "days.trimmed" in str(self) and ".tmp" not in self.name:
            if moved:
                raise OSError("the power went")
            moved.append(self.name)
        return real(self, target)

    with monkeypatch.context() as m:
        m.setattr(writer.Path, "replace", dies)
        with pytest.raises(OSError):
            writer.trim_half_days(tmp_path)
    assert writer.trim_half_days(tmp_path) == [HALF]
    writer.trim_done(tmp_path)
    assert writer.trim_half_days(tmp_path) == []


def test_a_trim_cut_short_before_the_paper_is_put_right_by_the_next(tmp_path, monkeypatch) -> None:
    from types import SimpleNamespace

    from click.testing import CliRunner

    from halal_trader import config
    from halal_trader.cli.lab import trim_half_days_cmd

    _with_history(tmp_path, late=20.0)
    rules.save(
        tmp_path,
        rules.Rule(
            id="to-the-close",
            title="",
            sell_at="close",
            filters=(),
            registered_at="2026-12-20T00:00:00+00:00",
        ),
    )
    monkeypatch.setattr(
        config, "get_settings", lambda: SimpleNamespace(resolve_data_dir=lambda: tmp_path)
    )

    def dies(*_: object) -> int:
        raise OSError("the power went")

    put_again: list[date] = []

    def again(data_dir, since):
        put_again.append(since)
        return 1

    with monkeypatch.context() as m:
        m.setattr(book, "paper_again", dies)
        assert CliRunner().invoke(trim_half_days_cmd).exit_code == 1  # the files are moved
    monkeypatch.setattr(book, "paper_again", again)
    first, second = (CliRunner().invoke(trim_half_days_cmd).output for _ in range(2))
    assert len(put_again) == 1 and put_again[0] <= HALF
    assert "1 paper sessions put again" in first
    assert "already ends at its close" in second
