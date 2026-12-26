"""The deep dive: when one is written, what a session keeps, what the page says."""

from __future__ import annotations

import asyncio
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace
from typing import Any

from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncEngine

from halal_trader.core.llm import spend
from halal_trader.core.llm.base import CallUsage
from halal_trader.portfolio import stock_reading
from halal_trader.portfolio.stock_reading import Sessions, Writer, briefing, due, note_due, waiting

NOW = datetime(2026, 12, 19, 18, 0, tzinfo=UTC)


def _page(symbol: str = "MU", filed: str = "2026-10-03") -> dict[str, Any]:
    return {
        "symbol": symbol,
        "name": "Micron Technology",
        "sector": "Semiconductors",
        "industry": "Semiconductors & related devices",
        "quote": {"session": "2026-12-18", "close": 101.5, "change": 0.012},
        "risk": {
            "sessions": 251,
            "volatility": 0.52,
            "max_drawdown": -0.38,
            "beta": 1.6,
            "return": 0.31,
            "benchmark_return": 0.12,
        },
        "halal": {
            "verdict": "halal",
            "screen": "2026-12-18",
            "reasons": [],
            "ratios": [{"key": "debt_ratio", "label": "Debt", "value": 0.08, "limit": 0.33}],
            "purify_share": 0.01,
        },
        "numbers": {
            "sector": "Semiconductors",
            "period_end": "2026-08-28",
            "filed": filed,
            "market_cap": 113e9,
            "groups": [
                {
                    "title": "Valuation",
                    "items": [
                        {
                            "key": "pe",
                            "label": "Price to earnings",
                            "kind": "x",
                            "better": "low",
                            "value": 7.2,
                            "sector_median": 38.3,
                            "peers": 28,
                        }
                    ],
                }
            ],
        },
        "deep_dive": None,
        "deep_dive_status": "off",
    }


def _says(words: str) -> SimpleNamespace:
    return SimpleNamespace(type="text", text=words)


def _calls(name: str, **args: Any) -> SimpleNamespace:
    return SimpleNamespace(type="tool_use", id=f"id-{name}", name=name, input=args)


READING = {
    "stance": "ahead",
    "confidence": "medium",
    "summary": "Memory prices are rising and the shares are cheap against their peers.",
    "body": "It sells memory.\n\nMargins are recovering.",
    "strengths": ["Cheap against peers", " "],
    "risks": ["Memory cycles turn fast"],
    "watch": ["Next quarter's gross margin"],
}


class FakeClaude:
    model = "claude-test"

    def __init__(self, *replies: list[Any]) -> None:
        self.replies = list(replies)
        self.seen: list[Any] = []
        self.last_usage = CallUsage()

    async def converse(self, messages: list[dict[str, Any]], **kw: Any) -> Any:
        self.seen.append((messages[0]["content"], kw))
        self.last_usage = CallUsage(input_tokens=10, output_tokens=5, cost_usd=0.02)
        reply = self.replies.pop(0) if len(self.replies) > 1 else self.replies[0]
        return SimpleNamespace(content=reply)


def test_a_reading_is_due_when_none_is_kept_it_is_old_or_a_newer_report_is_filed() -> None:
    kept = {"written_at": NOW - timedelta(days=10), "basis": {"filed": "2026-10-03"}}
    assert due(None, filed="2026-10-03", now=NOW)
    assert not due(kept, filed="2026-10-03", now=NOW)
    assert not due(kept, filed=None, now=NOW)
    assert due(kept, filed="2026-12-17", now=NOW)
    assert due({**kept, "written_at": NOW - timedelta(days=91)}, filed="2026-10-03", now=NOW)


def test_a_try_that_kept_nothing_holds_the_next_back_for_a_while() -> None:
    failed = {"started_at": NOW - timedelta(hours=1), "status": "failed"}
    assert waiting(failed, None, NOW)
    assert not waiting({**failed, "started_at": NOW - timedelta(hours=7)}, None, NOW)
    # A session left "running" by a process that died does not hold it for hours.
    running = {"started_at": NOW - timedelta(hours=1), "status": "running"}
    assert not waiting(running, None, NOW)
    assert waiting({**running, "started_at": NOW - timedelta(minutes=5)}, None, NOW)
    # A reading written after the try: the try is over.
    assert not waiting(failed, {"written_at": NOW}, NOW)
    assert not waiting(None, None, NOW)


def test_the_briefing_carries_the_page_and_the_quarters() -> None:
    quarters = [
        {
            "end": "2026-08-28",
            "revenue": 9_301e6,
            "gross_profit": None,
            "operating_income": None,
            "net_income": 1_885e6,
            "eps_diluted": 1.68,
            "growth": 37.5,
            "filed": "2026-10-03",
        }
    ]
    words = briefing(_page(), quarters, today=NOW.date())
    assert "Saturday 19 December 2026" in words
    assert "$101.50" in words and "31.0%" in words and "12.0%" in words
    assert "Price to earnings\t7.20x\t38.30x\t28" in words
    assert "9301\t-\t-\t1885\t1.68\t37.5" in words
    assert "Market cap $113.0B" in words


async def test_a_session_keeps_its_reading_with_its_price_and_report(engine: AsyncEngine) -> None:
    llm = FakeClaude([_says("reading"), _calls("finish", **READING)])
    sec = SimpleNamespace()  # the screen holds no CIK here, so it is never asked
    kept = await stock_reading.write_deep(engine, llm, _page(), news=None, sec=sec, now=NOW)
    assert kept is not None
    assert kept["stance"] == "ahead" and kept["price"] == 101.5
    basis = kept["basis"]
    assert basis["filed"] == "2026-10-03" and basis["confidence"] == "medium"
    assert basis["strengths"] == ["Cheap against peers"]  # the blank one is dropped
    # Only the read-only looks and finish were offered.
    offered = {t.name for t in llm.seen[0][1]["tools"]}
    assert offered == {"news", "filings", "read_filing", "finish"}
    async with engine.connect() as conn:
        row = (
            await conn.execute(text("SELECT book, trigger, status, cost_usd FROM agent_sessions"))
        ).one()
        cost = (await conn.execute(text("SELECT cost_usd FROM stock_readings"))).scalar()
    assert (row.book, row.trigger, row.status) == ("reading", "MU", "done")
    assert cost == row.cost_usd > 0
    shown = stock_reading.shown(kept)
    assert shown["stance_label"] == "Ahead" and shown["report"] == "2026-10-03"


async def test_a_session_that_never_gives_a_reading_keeps_nothing(engine: AsyncEngine) -> None:
    assert (
        await stock_reading.write_deep(
            engine, FakeClaude([_says("hmm")]), _page(), news=None, sec=None, now=NOW
        )
        is None
    )
    wrong = FakeClaude([_calls("finish", **(READING | {"stance": "buy"}))])
    assert await stock_reading.write_deep(engine, wrong, _page(), news=None, sec=None) is None
    async with engine.connect() as conn:
        assert (await conn.execute(text("SELECT count(*) FROM stock_readings"))).scalar() == 0


async def test_the_page_starts_one_reading_and_shows_it_once_written(engine: AsyncEngine) -> None:
    started: list[str] = []
    gate = asyncio.Event()

    async def session(page: dict[str, Any]) -> dict[str, Any] | None:
        started.append(page["symbol"])
        await gate.wait()
        llm = FakeClaude([_calls("finish", **READING)])
        return await stock_reading.write_deep(engine, llm, page, news=None, sec=None)

    writer = Writer(engine, Sessions(session))
    now = datetime.now(UTC)
    first = await writer.attach(_page(), now=now)
    second = await writer.attach(_page(), now=now)
    assert first["deep_dive_status"] == second["deep_dive_status"] == "writing"
    assert first["deep_dive"] is None
    gate.set()
    await writer.wait()
    assert started == ["MU"]
    ready = await writer.attach(_page(), now=now)
    assert ready["deep_dive_status"] == "ready"
    assert ready["deep_dive"]["summary"] == READING["summary"]
    assert started == ["MU"]  # not due again
    # A newer report: the old reading stays on the page while the new one is written.
    gate.clear()
    again = await writer.attach(_page(filed="2026-12-17"), now=now)
    assert again["deep_dive_status"] == "writing" and again["deep_dive"] is not None
    gate.set()
    await writer.wait()
    assert started == ["MU", "MU"]


async def test_a_spent_pool_pauses_the_readings_for_the_day(engine: AsyncEngine) -> None:
    async def session(page: dict[str, Any]) -> dict[str, Any] | None:
        raise spend.BudgetExhausted("monthly readings budget reached")

    writer = Writer(engine, Sessions(session))
    now = datetime.now(UTC)
    assert (await writer.attach(_page(), now=now))["deep_dive_status"] == "writing"
    await writer.wait()
    assert (await writer.attach(_page("NVDA"), now=now))["deep_dive_status"] == "paused"


async def test_a_stock_the_screen_does_not_pass_starts_no_paid_reading(engine: AsyncEngine) -> None:
    async def paid(page: dict[str, Any]) -> None:
        raise AssertionError("a reading was started")

    writer = Writer(engine, Sessions(paid))
    page = _page()
    page["halal"] = {**page["halal"], "verdict": "not_halal"}
    assert (await writer.attach(page, now=NOW))["deep_dive_status"] == "off"
    assert not writer.writing("MU")


async def test_without_a_model_the_page_says_off(engine: AsyncEngine) -> None:
    page = await Writer(engine, None).attach(_page(), now=NOW)
    assert page["deep_dive"] is None and page["deep_dive_status"] == "off"


def test_the_readings_pool_is_its_own_and_capped_by_the_day() -> None:
    from halal_trader.config import LLMSettings

    llm = LLMSettings()
    meter = stock_reading.readings_meter(None, SimpleNamespace(llm=llm))  # type: ignore[arg-type]
    assert spend.POOLS["readings"] == "readings"
    assert meter.cap_usd == llm.daily_readings_usd > 0
    assert spend.monthly_cap_for("readings", llm) == llm.monthly_readings_usd > 0


# ── the note ─────────────────────────────────────────────────────────


def _article(headline: str, at: datetime) -> SimpleNamespace:
    return SimpleNamespace(headline=headline, summary="", created_at=at, symbols=["MU"])


class Silent(FakeClaude):
    async def converse(self, messages: list[dict[str, Any]], **kw: Any) -> Any:
        raise AssertionError("the model was asked")


NOTE = {"stance": "level", "summary": "Guidance was raised again.", "body": "Prices still rise."}


async def _deep(engine: AsyncEngine, page: dict[str, Any] | None = None) -> dict[str, Any]:
    llm = FakeClaude([_calls("finish", **READING)])
    kept = await stock_reading.write_deep(engine, llm, page or _page(), news=None, sec=None)
    assert kept is not None
    return kept


def test_a_note_is_looked_for_after_a_quiet_spell_or_at_once_on_a_jump() -> None:
    last = {"written_at": NOW - timedelta(hours=2), "price": 100.0}
    assert not note_due(last, close=104.0, now=NOW)
    assert note_due(last, close=91.0, now=NOW)  # a jump
    assert note_due({**last, "written_at": NOW - timedelta(hours=7)}, close=100.0, now=NOW)
    assert not note_due(None, close=100.0, now=NOW)
    assert not note_due(last, close=None, now=NOW)


async def test_nothing_new_and_a_small_move_ask_no_model(engine: AsyncEngine) -> None:
    deep = await _deep(engine)
    old = _article("Before the reading", deep["written_at"] - timedelta(days=1))
    page = _page() | {"quote": {"session": "2026-12-21", "close": 102.0}}
    kept = await stock_reading.write_note(
        engine, Silent(), page, deep=deep, last=deep, articles=[old]
    )
    assert kept is None


async def test_a_note_says_what_changed_and_whether_the_stance_did(engine: AsyncEngine) -> None:
    deep = await _deep(engine)
    news = _article("Micron raises its guidance", deep["written_at"] + timedelta(hours=3))
    page = _page() | {"quote": {"session": "2026-12-21", "close": 111.65}}
    llm = FakeClaude([_calls("finish", **NOTE)])
    note = await stock_reading.write_note(engine, llm, page, deep=deep, last=deep, articles=[news])
    assert note is not None
    told = llm.seen[0][0]
    assert "Micron raises its guidance" in told and "+10.0%" in told and "Ahead" in told
    basis = note["basis"]
    assert basis["revised"] and basis["was"] == "ahead" and basis["move"] == 0.1
    assert basis["news"] == ["Micron raises its guidance"]
    shown = stock_reading.shown_note(note)
    assert shown["revised"] and shown["was"] == "Ahead" and shown["stance_label"] == "Level"
    async with engine.connect() as conn:
        kinds = (
            (await conn.execute(text("SELECT kind FROM agent_sessions ORDER BY id")))
            .scalars()
            .all()
        )
    assert kinds == ["page", "note"]
    # A note's session never holds back the next deep dive.
    assert (await stock_reading.last_try(engine, "MU"))["status"] == "done"


async def test_the_page_starts_a_note_after_a_quiet_spell_and_shows_it(
    engine: AsyncEngine,
) -> None:
    deep = await _deep(engine)
    asked: list[tuple[str, int]] = []

    async def note(page: dict[str, Any], d: dict[str, Any], last: dict[str, Any]) -> Any:
        asked.append((page["symbol"], last["id"]))
        news = [_article("News", d["written_at"] + timedelta(minutes=5))]
        llm = FakeClaude([_calls("finish", **NOTE)])
        return await stock_reading.write_note(engine, llm, page, deep=d, last=last, articles=news)

    async def no_deep(page: dict[str, Any]) -> Any:
        raise AssertionError("no deep dive is due")

    writer = Writer(engine, Sessions(no_deep, note))
    soon = deep["written_at"] + timedelta(hours=1)
    assert (await writer.attach(_page(), now=soon))["note"] is None
    assert asked == []  # too soon, and no jump
    later = deep["written_at"] + timedelta(hours=7)
    await writer.attach(_page(), now=later)
    await writer.wait()
    assert asked == [("MU", deep["id"])]
    page = await writer.attach(_page(), now=later + timedelta(minutes=10))
    assert page["note"]["summary"] == NOTE["summary"]
    assert page["deep_dive"]["stance"] == "ahead"
    assert asked == [("MU", deep["id"])]  # looked for at most once an hour


def test_a_price_read_in_the_session_is_not_called_a_close() -> None:
    """21 December 2026, 09:34: $143.05 was given as that day's close, which was $139.03."""
    page = _page("TWST")
    page["quote"] = {
        "session": "2026-12-21",
        "complete": False,
        "close": 143.05,
        "change": 0.0972,
        "previous": {"session": "2026-12-18", "close": 130.38},
    }
    said = briefing(page, [], today=NOW.date())
    assert "Last close" not in said
    assert "Price now $143.05, the session of 2026-12-21 not finished" in said
    assert "the last close was $130.38 on 2026-12-18" in said

    wrote = {"written_at": NOW, "price": 130.0, "stance": "ahead", "summary": "S.", "basis": {}}
    note = stock_reading.note_briefing(page, wrote, wrote, [], today=NOW.date())
    assert "at the close of" not in note
    assert "+10.0%, to $143.05 now, the session of 2026-12-21 not finished" in note

    page["quote"] |= {"complete": True}
    assert "Last close $143.05 on 2026-12-21 (+9.7% on the day)." in briefing(
        page, [], today=NOW.date()
    )
    done = stock_reading.note_briefing(page, wrote, wrote, [], today=NOW.date())
    assert "to $143.05 at the close of 2026-12-21." in done
