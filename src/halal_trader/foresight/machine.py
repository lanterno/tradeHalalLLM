"""The idea machine: every night Claude invents, code examines, and most are buried.

Claude is given the fields, the functions, and the graveyard: what was tried and
how it did in the learning years. It writes new ideas as formulas (``formula.py``)
with the hunch behind each. Then no opinion counts:

1. the learning years (2016-2021). An idea that shows nothing there is buried;
2. the test years (2022-2024), against a bar that rises with every idea that has
   ever sat it. Claude is told only pass or fail, or it would tune to them;
3. the sealed years (2025 on), one look;
4. paper. Claude may remember these years, so even an idea that passed all three
   has proved nothing until it forecasts days that had not happened yet.
"""

from __future__ import annotations

import asyncio
import logging
import re
from dataclasses import dataclass, field, replace
from datetime import date
from pathlib import Path
from typing import Any, Final

import numpy as np
from sqlalchemy.ext.asyncio import AsyncEngine

from halal_trader.agent import kept
from halal_trader.agent.ideas import one_a_company
from halal_trader.agent.panel import FEATURES, Floats, Panel
from halal_trader.core.llm.base import BaseLLM
from halal_trader.core.llm.tools import Tool
from halal_trader.foresight import exam, ledger
from halal_trader.foresight.data import EXTRAS
from halal_trader.foresight.domino import FIELDS as DOMINO
from halal_trader.foresight.exam import Grade
from halal_trader.foresight.formula import FUNCTIONS, BadFormula, Language, expand, readable
from halal_trader.foresight.ledger import ON_PAPER, Idea

logger = logging.getLogger(__name__)

A_NIGHT: Final = 8
GRAVES_SHOWN: Final = 60
NOT_RUN: Final = "could not be run"
NOTHING: Final = "buried: nothing in the learning years"
RANKED_ONLY: Final = (
    "buried: ranked well in the learning years, but its ten strongest lost to the average after "
    "costs"
)

TOOL: Final = Tool(
    name="propose_ideas",
    description="Hand in tonight's ideas, and the data you wished you had.",
    input_schema={
        "type": "object",
        "additionalProperties": False,
        "required": ["ideas", "wish"],
        "properties": {
            "ideas": {
                "type": "array",
                "items": {
                    "type": "object",
                    "additionalProperties": False,
                    "required": ["name", "hunch", "why_missed", "formula", "hold"],
                    "properties": {
                        "name": {"type": "string", "description": "2 to 5 plain words"},
                        "hunch": {
                            "type": "string",
                            "description": "what is really happening, and to whom, in 1-2 "
                            "sentences",
                        },
                        "why_missed": {
                            "type": "string",
                            "description": "why professionals leave it: too small, too dull, too "
                            "slow, or nobody has put the two things together",
                        },
                        "formula": {"type": "string", "description": "higher means buy"},
                        "hold": {"type": "integer", "enum": list(exam.HOLDS)},
                    },
                },
            },
            "wish": {
                "type": "string",
                "description": "one free public source of data, not among the fields, that would "
                "show something before prices do, and what you would do with it",
            },
        },
    },
)

SYSTEM: Final = """\
You invent trading ideas for a small home-built fund that buys US stocks and never sells short. \
It cannot win on speed, and it cannot win by knowing the famous patterns: momentum, reversal, \
value, quality, earnings drift and buying on good news have all been tried here and failed. It is \
small, patient and unembarrassed, so it can act on things a professional would not bother with or \
could not explain to a client.

Look for a thing that has already happened and has not reached the price: somebody forced to act, \
a consequence two steps away, an absence nobody remarks on, two dull facts that mean something \
together. Start from what people and companies do, not from the shape of a chart, and write the \
formula last. Make tonight's ideas unlike each other and unlike the graveyard. A clean, simple \
formula beats an intricate one, which only fits the past.

Make three or so of them stand on earlier ideas, which you name as idea("its-name"). A buried \
idea may still hold a little truth. Ask when it would work and when it would not (only where \
nobody is looking, only after a shock, only in one kind of company), or put two together that are \
wrong at different times. Say in the hunch why the two belong together: adding up failures until \
something fits is how people fool themselves.

Each idea gives every stock a number each day; the highest are bought at the next open and held \
5 or 20 sessions, and judged against the average stock the fund could have bought. Code runs the \
formulas, so use only the fields and functions given, exactly as written."""


def fields_of(panel: Panel, extras: dict[str, Floats]) -> dict[str, Floats]:
    return {name: panel.feature(name) for name in FEATURES} | extras


def _book_of_words() -> str:
    lines = ["Fields (one number per stock and day; missing where unknown):"]
    lines += [f"- {k}: {v}" for k, v in (FEATURES | EXTRAS | DOMINO).items()]
    lines += ["", "Functions, and + - * / < > between values:"]
    lines += [f"- {k}" + (f": {v}" if v else "") for k, v in FUNCTIONS.items()]
    lines += [
        '- idea("name"): what an earlier idea says, its formula written out in full; any one from '
        "the list below that could be run",
        "",
        "The customers_, chain_ and suppliers_ fields are known for the few companies whose "
        "annual reports name such a company, and missing for the rest.",
        "Some fields were mended at the end of 2026, so an old formula may read a little "
        "differently today. What was buried stays buried: do not hand it in again for that.",
    ]
    return "\n".join(lines)


def _graveyard(past: list[Idea]) -> str:
    if not past:
        return "The graveyard is empty: yours are the first."
    lines = [
        "The graveyard (in the learning years: rank correlation, where 0 is luck and t must pass "
        "about 2; then what its ten strongest made over the average stock in one holding period, "
        "after costs, which must be above 0):"
    ]
    for p in past[:GRAVES_SHOWN]:
        lines.append(
            f"- {p.name}, held {p.hold}: {p.written or p.formula} | {_learned(p)} | {_fate(p)}"
        )
    return "\n".join(lines)


def _learned(p: Idea) -> str:
    if not p.learn:
        return "-"
    top = p.learn.get("top_vs_halal_pct")
    return f"{p.learn['rank_corr']:+.3f}, t {p.learn['rank_corr_t']:+.1f}" + (
        f", top ten {top:+.3f}%" if top is not None else ""
    )


def _fate(p: Idea) -> str:
    """The verdict as stored, but for the early ones that called two different failures
    "nothing": a row of the ledger is never changed, so it is told right here."""
    if p.verdict == NOTHING and p.learn and _ranked(p.learn):
        return RANKED_ONLY
    return p.verdict


def _ranked(learn: dict[str, Any]) -> bool:
    return bool(learn.get("rank_corr_t", 0.0) >= learn.get("t_needed", float("inf")))


def _slug(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-")[:60] or "unnamed"


async def propose(
    llm: BaseLLM, past: list[Idea], n: int = A_NIGHT, *, keep_in: tuple[Path, date] | None = None
) -> tuple[list[Idea], str]:
    page = f"{_book_of_words()}\n\n{_graveyard(past)}\n\nHand in {n} new ideas."
    if keep_in is not None:
        kept.keep(keep_in[0], "foresight", "ideas", keep_in[1], system=SYSTEM, page=page)
    calls = await llm.generate_tool_call(
        page,
        tools=[TOOL],
        system=SYSTEM,
        force_tool=TOOL.name,
    )
    args = calls[0].args
    ideas = []
    for raw in args.get("ideas", [])[:n]:
        hold = int(raw["hold"])
        if hold in exam.HOLDS:
            ideas.append(
                Idea(
                    name=_slug(str(raw["name"])),
                    formula=str(raw["formula"]).strip(),
                    hold=hold,
                    hunch=str(raw["hunch"])[:600],
                    why_missed=str(raw["why_missed"])[:400],
                    author=llm.model,
                )
            )
    return ideas, str(args.get("wish", ""))[:600]


def judge(
    panel: Panel, scores: Floats, hold: int, results: Floats, *, sat_before: int
) -> tuple[dict[str, Any], str]:
    """The exams in order, stopping at the first one failed: (grades, verdict)."""
    grades: dict[str, Any] = {}

    def sit(name: str, period: Any, before: int) -> Grade | None:
        grade = exam.examine(panel, scores, hold, period, tried_before=before, results=results)
        grades[name] = grade.as_dict() if grade else None
        return grade

    learned = sit("learn", exam.LEARN, 0)
    if learned is None:
        return grades, "buried: speaks about too few stocks to be judged"
    if not learned.passed:
        return grades, RANKED_ONLY if _ranked(learned.as_dict()) else NOTHING
    tested = sit("test", exam.TEST, sat_before)
    if tested is None or not tested.passed:
        return grades, "buried: failed the test years"
    opened = sit("sealed", exam.SEALED, 0)
    if opened is None or opened.rank_corr <= 0 or opened.top_vs_halal_pct <= 0:
        return grades, "buried: failed the sealed years"
    return grades, ON_PAPER


def earlier(past: list[Idea]) -> dict[str, str]:
    """What ``idea("name")`` stands for: the newest idea of that name that could be run.
    One that spoke about too few stocks to be judged alone can still serve another."""
    return {
        p.name: p.formula
        for p in reversed(past)
        if readable(p.formula) and not p.verdict.startswith(NOT_RUN)
    }


@dataclass
class Night:
    tried: list[tuple[Idea, str]] = field(default_factory=list)
    wish: str = ""

    @property
    def alive(self) -> list[Idea]:
        return [i for i, verdict in self.tried if verdict == ON_PAPER]


async def examine_ideas(
    engine: AsyncEngine, panel: Panel, fields: dict[str, Floats], ideas: list[Idea]
) -> list[tuple[Idea, str]]:
    """Every idea examined and written down, whatever became of it."""
    one_row = one_a_company(panel)
    language = Language(fields, one_row, panel.sectors)
    past = await ledger.past_ideas(engine)
    known = earlier(past)
    seen = {(p.formula, p.hold) for p in past}
    results: dict[int, Floats] = {}
    out = []
    for written in ideas:
        idea, unreadable = written, ""
        try:
            full, on = expand(written.formula, known)
            if on:
                idea = replace(written, formula=full, written=written.formula, builds_on=tuple(on))
        except BadFormula as exc:
            unreadable = str(exc)
        if (idea.formula, idea.hold) in seen:
            continue  # the same question gets the same answer, and is not a new try
        seen.add((idea.formula, idea.hold))
        if idea.hold not in results:
            results[idea.hold] = await asyncio.to_thread(exam.outcomes, panel, idea.hold)
        before = await ledger.sat_the_test(engine)
        grades: dict[str, Any] = {}
        try:
            if unreadable:
                raise BadFormula(unreadable)
            scores = await asyncio.to_thread(language.run, idea.formula)
            scores = np.where(one_row, scores, np.nan).astype(np.float32)
            grades, verdict = await asyncio.to_thread(
                judge, panel, scores, idea.hold, results[idea.hold], sat_before=before
            )
        except BadFormula as exc:
            verdict = f"{NOT_RUN}: {exc}"
        await ledger.record_idea(engine, idea, grades, through=panel.as_of, verdict=verdict)
        logger.info("idea %s (held %d): %s", idea.name, idea.hold, verdict)
        out.append((idea, verdict))
    return out


async def night(
    engine: AsyncEngine,
    llm: BaseLLM,
    panel: Panel,
    fields: dict[str, Floats],
    n: int = A_NIGHT,
    *,
    keep_in: Path | None = None,
) -> Night:
    ideas, wish = await propose(
        llm,
        await ledger.past_ideas(engine),
        n,
        keep_in=(keep_in, panel.as_of) if keep_in is not None else None,
    )
    if wish:
        await ledger.record_wish(engine, wish, panel.as_of)
    return Night(await examine_ideas(engine, panel, fields, ideas), wish)
