"""What is written down stays as written, and the paper book's money adds up."""

from __future__ import annotations

from dataclasses import replace
from datetime import date, datetime
from typing import Any
from unittest.mock import ANY

import numpy as np
import pytest
from sqlalchemy.ext.asyncio import AsyncEngine

from halal_trader.agent.ideas import COST
from halal_trader.core.llm.tools import ToolCall
from halal_trader.foresight import ledger, machine, oracle, record
from halal_trader.foresight.ledger import Idea
from halal_trader.market_hours import MARKET_TZ
from tests.agent._support import panel


class Says:
    """A model that answers every call with the same arguments."""

    model = "fake"

    def __init__(self, **args: Any) -> None:
        self._args = args
        self.asked: list[str] = []

    async def generate_tool_call(self, prompt: str, **_: Any) -> list[ToolCall]:
        self.asked.append(prompt)
        return [ToolCall(name="x", args=self._args)]


def _idea(formula: str, name: str = "quiet ones") -> dict[str, Any]:
    return {"name": name, "hunch": "h", "why_missed": "w", "formula": formula, "hold": 5}


async def test_a_forecast_is_written_once(engine: AsyncEngine) -> None:
    day = date(2026, 12, 16)
    assert await ledger.record_forecast(engine, "claude", day, 5, {"AAA": 0.6})
    assert not await ledger.record_forecast(engine, "claude", day, 5, {"AAA": 0.1})
    assert await ledger.record_forecast(engine, "claude", day, 20, {"AAA": 0.4})
    got = await ledger.forecasts(engine)
    assert got == {("claude", 5): {day: {"AAA": 0.6}}, ("claude", 20): {day: {"AAA": 0.4}}}


async def test_a_forecast_is_refused_once_its_session_has_opened(
    engine: AsyncEngine, monkeypatch: pytest.MonkeyPatch
) -> None:
    friday = date(2026, 12, 18)
    clock = [datetime(2026, 12, 21, 9, 29, tzinfo=MARKET_TZ)]  # the Monday after
    monkeypatch.setattr(ledger, "now_eastern", lambda: clock[0])
    assert await ledger.record_forecast(engine, "claude", friday, 5, {"AAA": 0.6})
    clock[0] = datetime(2026, 12, 21, 9, 30, tzinfo=MARKET_TZ)
    with pytest.raises(ledger.TooLate):
        await ledger.record_forecast(engine, "claude", friday, 20, {"AAA": 0.6})
    assert list(await ledger.forecasts(engine)) == [("claude", 5)]


async def test_every_idea_is_recorded_and_the_next_inventor_sees_the_grave(
    engine: AsyncEngine,
) -> None:
    p = panel()
    fields = {"ret_5": p.feature("ret_5"), "ret_20": p.feature("ret_20")}
    llm = Says(ideas=[_idea("-ret_5"), _idea("peek(ret_5)", "a cheat")], wish="ship positions")
    night = await machine.night(engine, llm, p, fields)  # type: ignore[arg-type]
    verdicts = {i.name: v for i, v in night.tried}
    assert verdicts["quiet-ones"].startswith("buried")
    assert verdicts["a-cheat"].startswith("could not be run")
    again = await machine.night(engine, llm, p, fields)  # type: ignore[arg-type]
    assert again.tried == []  # the same question is not asked twice
    assert "quiet-ones, held 5: -ret_5" in llm.asked[1]
    assert await ledger.sat_the_test(engine) == 0  # neither got that far


async def test_an_idea_can_stand_on_an_earlier_one_and_keeps_its_meaning(
    engine: AsyncEngine,
) -> None:
    p = panel()
    fields = {f: p.feature(f) for f in ("ret_5", "ret_20", "volume_ratio")}

    async def night(*ideas: dict[str, Any]) -> list[Any]:
        llm = Says(ideas=list(ideas), wish="")
        return (await machine.night(engine, llm, p, fields)).tried  # type: ignore[arg-type]

    await night(_idea("-ret_5"))
    on_it = 'rank(idea("quiet-ones")) * (volume_ratio < 1)'
    ((idea, verdict),) = await night(_idea(on_it, "when nobody trades"))
    assert idea.formula == "rank(-ret_5) * (volume_ratio < 1)" and idea.written == on_it
    assert idea.builds_on == ("quiet-ones",) and not verdict.startswith("could not")
    await night(_idea("ret_20"))  # takes the same name
    newest, middle, _ = await ledger.past_ideas(engine)
    assert newest.name == "quiet-ones" and middle == replace(idea, verdict=verdict, learn=ANY)
    third = await night(
        _idea('idea("when-nobody-trades") + idea("quiet-ones")', "both"),
        _idea('idea("never-was")', "a ghost"),
    )
    assert third[0][0].formula == "rank(-ret_5) * (volume_ratio < 1) + ret_20"
    assert "no earlier idea" in third[1][1]


async def test_only_the_learning_years_are_shown_to_the_inventor(engine: AsyncEngine) -> None:
    idea = Idea("x", "ret_5", 5, "h", "w", "fake")
    grades = {
        "learn": {"rank_corr": 0.031, "rank_corr_t": 2.4},
        "test": {"rank_corr": 0.0777, "rank_corr_t": 1.1},
    }
    await ledger.record_idea(
        engine, idea, grades, through=date(2026, 1, 1), verdict="buried: failed the test years"
    )
    assert await ledger.sat_the_test(engine) == 1
    llm = Says(ideas=[], wish="")
    await machine.propose(llm, await ledger.past_ideas(engine))  # type: ignore[arg-type]
    assert "+0.031" in llm.asked[0] and "0.0777" not in llm.asked[0]


async def test_claude_forecasts_only_what_is_on_the_page(engine: AsyncEngine) -> None:
    p = panel()
    blank = np.full_like(p.close, np.nan)
    extras = dict.fromkeys((*oracle.EXTRA_COLUMNS, "news_burst"), blank)
    names = oracle.shortlist(p, extras)
    assert len(names) == len(set(names)) == 40 and names == oracle.shortlist(p, extras)
    said = [
        {"symbol": names[0], "why": "r", "in_5": 60, "in_20": 100},
        {"symbol": "ELSE", "why": "r", "in_5": 90, "in_20": 90},
    ]
    chances, _ = await oracle.forecast(engine, Says(forecasts=said), p, extras)  # type: ignore[arg-type]
    assert chances == {5: {names[0]: 0.6}, 20: {names[0]: 0.99}}


def test_marks_wait_for_the_outcome_and_tell_skill_from_its_opposite() -> None:
    p = panel()
    t = 500
    real = record.outcomes(p, 5)[:, t]
    sure = {p.symbols[i]: 0.9 if real[i] > np.nanmedian(real) else 0.1 for i in range(40)}
    made = {
        ("claude", 5): {p.days[t]: sure, p.days[-2]: sure},
        ("fool", 5): {p.days[t]: {s: -x for s, x in sure.items()}},
    }
    by = {m.forecaster: m for m in record.marks(p, made, probabilities=frozenset({"claude"}))}
    assert by["claude"].right_pct == 100 and by["claude"].nights == by["claude"].waiting == 1
    assert by["claude"].brier == pytest.approx(0.01, abs=1e-3)
    assert by["fool"].right_pct == 0 and by["fool"].brier is None


def _bold(p: Any, nights: dict[int, list[str]]) -> record.BoldBook:
    said = {p.days[t]: {s: 1 - k / 100 for k, s in enumerate(order)} for t, order in nights.items()}
    return record.bold_book(p, {("claude", 5): said})


def test_the_bold_book_buys_the_top_ten_at_the_next_open_and_holds() -> None:
    p = panel(days=120)
    order = p.symbols[:40]
    book = _bold(p, {100: order})
    grew = np.mean([p.close[i, -1] / p.open[i, 101] for i in range(10)])
    assert book.since == p.days[101] and book.holds == order[:10]
    assert book.value == pytest.approx(grew * (1 - COST), rel=1e-4)
    spus = p.row["SPUS"]
    assert book.halal == pytest.approx(p.close[spus, -1] / p.open[spus, 101], rel=1e-4)


def test_the_bold_book_looks_again_after_five_sessions_not_before() -> None:
    p = panel(days=120)
    first, second = p.symbols[:40], p.symbols[:40][::-1]
    assert _bold(p, {100: first, 102: second}).holds == first[:10]
    book = _bold(p, {100: first, 105: second})
    assert book.holds == second[:10]
    one = np.mean([p.open[i, 106] / p.open[i, 101] for i in range(10)]) * (1 - COST)
    two = np.mean([p.close[p.row[s], -1] / p.open[p.row[s], 106] for s in second[:10]])
    assert book.value == pytest.approx(one * two * (1 - 2 * COST), rel=1e-3)


def test_before_the_next_open_the_bold_book_only_says_what_it_will_buy() -> None:
    p = panel(days=120)
    book = _bold(p, {119: p.symbols[:40]})
    assert book.since is None and book.next_buys == p.symbols[:10] and book.value == 1.0


def test_the_status_shows_the_forecasts_after_the_repair_apart(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import asyncio
    from types import SimpleNamespace

    from click.testing import CliRunner

    from halal_trader.agent import panel as panels
    from halal_trader.cli import foresight as cli

    p = panel(days=120)
    said = {s: 1 - k / 100 for k, s in enumerate(p.symbols[:40])}

    async def made(_: Any) -> Any:
        return {("claude", 5): {p.days[90]: said, p.days[100]: said}}

    async def loaded(_: Any) -> Any:
        return p

    printed: list[str] = []
    monkeypatch.setattr(ledger, "forecasts", made)
    monkeypatch.setattr(panels, "load_panel", loaded)
    monkeypatch.setattr(cli.console, "print", lambda x: printed.append(str(x)))

    def status(on: str) -> str:
        settings = SimpleNamespace(inputs_repaired_on=on)
        monkeypatch.setattr(cli, "run_db", lambda work: asyncio.run(work(None, settings)))
        printed.clear()
        result = CliRunner().invoke(cli.foresight_status, [])
        assert result.exit_code == 0, result.exception
        return "\n".join(printed)

    whole = status("")
    assert whole.count("over 2 nights") == 1 and "Before" not in whole
    cut = status(p.days[95].isoformat())
    assert cut.count("over 1 nights") == 2 and cut.count("over 2 nights") == 1
    assert f"since {p.days[91]}" in cut  # the whole book
    assert f"since {p.days[101]}" in cut  # the one begun again on the repaired inputs
