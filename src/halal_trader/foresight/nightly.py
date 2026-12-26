"""The night's work, once the day's bars, news and filings are stored.

Read the annual reports filed since last night into the domino map; let every
living forecaster write down tomorrow; invent and examine new ideas. Each part
stands alone: one that fails is reported and the others still run. Claude's calls
are charged to the research pool, which can never silence the bot or the agent.
"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path
from typing import Any

import numpy as np
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncEngine

from halal_trader.agent.ideas import one_a_company
from halal_trader.agent.panel import Floats, Panel
from halal_trader.compliance.sec import SecClient
from halal_trader.config import Settings
from halal_trader.core.llm import spend
from halal_trader.core.llm.base import BaseLLM
from halal_trader.core.llm.factory import create_agent_llm, create_classifier_llm
from halal_trader.foresight import domino, ledger, links, machine, oracle
from halal_trader.foresight.data import load_extras
from halal_trader.foresight.formula import Language
from halal_trader.foresight.ledger import ON_PAPER
from halal_trader.portfolio import stock_numbers

logger = logging.getLogger(__name__)

REPORTS_A_NIGHT = 60  # more than the busiest night files; a backlog takes a few


@dataclass
class Done:
    day: date
    reports_read: int = 0
    numbers_read: int = 0
    forecast_by: list[str] = field(default_factory=list)
    ideas: machine.Night = field(default_factory=machine.Night)
    errors: list[str] = field(default_factory=list)

    def line(self) -> str:
        """One line for the operator."""
        said = [f"{len(self.forecast_by)} forecasters wrote down tomorrow"]
        if self.numbers_read:
            said.append(f"{self.numbers_read} companies' numbers read again")
        if self.ideas.tried:
            alive = self.ideas.alive
            said.append(
                f"{len(self.ideas.tried)} new ideas examined, "
                + (f"now on paper: {', '.join(i.name for i in alive)}" if alive else "all buried")
            )
        if self.errors:
            said.append("failed: " + "; ".join(self.errors))
        return "; ".join(said)


async def load_fields(engine: AsyncEngine, panel: Panel) -> dict[str, Floats]:
    """Everything a formula may name."""
    extras = await load_extras(engine, panel)
    extras |= await domino.load_fields(
        engine, await links.reports(engine), panel.days, panel.symbols
    )
    return await asyncio.to_thread(machine.fields_of, panel, extras)


async def already_done(engine: AsyncEngine, day: date) -> bool:
    async with engine.connect() as conn:
        return (
            await conn.execute(
                text(
                    'SELECT 1 FROM quant_trials WHERE kind = :k AND "window" = :d '
                    "AND name LIKE :n LIMIT 1"
                ),
                {
                    "k": ledger.FORECAST,
                    "d": day.isoformat(),
                    "n": f"{ledger.PREFIX}{oracle.NAME}.%",
                },
            )
        ).first() is not None


async def _forecast_ideas(
    engine: AsyncEngine, panel: Panel, fields: dict[str, Floats]
) -> list[str]:
    """Every idea on paper ranks every stock that could be bought, one row a company."""
    can_buy = one_a_company(panel)
    language = Language(fields, can_buy, panel.sectors)
    wrote = []
    for idea in await ledger.past_ideas(engine):
        if idea.verdict != ON_PAPER:
            continue
        scores = await asyncio.to_thread(language.run, idea.formula)
        tonight = {
            panel.symbols[i]: round(float(scores[i, -1]), 6)
            for i in np.flatnonzero(can_buy[:, -1])
            if np.isfinite(scores[i, -1])
        }
        if await ledger.record_forecast(engine, idea.name, panel.as_of, idea.hold, tonight):
            wrote.append(idea.name)
    return wrote


async def _forecasts(
    engine: AsyncEngine,
    thinker: BaseLLM,
    panel: Panel,
    fields: dict[str, Floats],
    done: Done,
    part: Callable[[str, Awaitable[Any]], Awaitable[Any]],
    keep_in: Path,
) -> None:
    await part("noting the inputs", ledger.note_inputs(engine, panel.as_of))
    done.forecast_by += await part("ideas' forecasts", _forecast_ideas(engine, panel, fields)) or []
    told = await part(
        "Claude's forecasts", _forecast_claude(engine, thinker, panel, fields, keep_in)
    )
    done.forecast_by += told or []


async def _forecast_claude(
    engine: AsyncEngine, thinker: BaseLLM, panel: Panel, fields: dict[str, Floats], keep_in: Path
) -> list[str]:
    chances, why = await oracle.forecast(engine, thinker, panel, fields, keep_in=keep_in)
    told = oracle.PROMPT.version_id
    return [
        f"{oracle.NAME}.{hold}"
        for hold, scores in chances.items()
        if await ledger.record_forecast(
            engine, oracle.NAME, panel.as_of, hold, scores, why=why, prompt=told
        )
    ]


async def run(
    engine: AsyncEngine,
    settings: Settings,
    panel: Panel,
    *,
    invent: bool = True,
    evening_finished: bool = True,
) -> Done:
    done = Done(panel.as_of)
    keep_in = settings.resolve_data_dir()
    if not evening_finished:
        done.errors.append(
            "the evening run, which did not finish: the day's news and filings may be missing"
        )

    async def part(name: str, work: Any) -> Any:
        try:
            return await work
        except Exception as exc:  # reported below; the other parts still run
            logger.exception("foresight: %s failed", name)
            done.errors.append(f"{name} ({exc!r})"[:200])
            return None

    thinker = create_agent_llm(settings)
    with spend.metered(spend.research_meter(engine, settings)):
        if "@" in settings.edgar.user_agent:
            sec = SecClient(settings.edgar.user_agent)
            try:
                read = await part(
                    "reading reports",
                    links.read_reports(
                        engine, sec, create_classifier_llm(settings), most=REPORTS_A_NIGHT
                    ),
                )
                done.reports_read = read[0] if read else 0
                # The stock page's figures (no model): the stalest of the halal list.
                done.numbers_read = (
                    await part("stock numbers", stock_numbers.refresh(engine, sec)) or 0
                )
            finally:
                await sec.aclose()
        fields = await part("loading the data", load_fields(engine, panel))
        if fields is None:
            return done
        if ledger.in_time(panel.as_of):
            await _forecasts(engine, thinker, panel, fields, done, part, keep_in)
        else:
            done.errors.append(f"forecasts (the session after {panel.as_of} has opened)")
        if invent:
            done.ideas = (
                await part(
                    "new ideas", machine.night(engine, thinker, panel, fields, keep_in=keep_in)
                )
                or machine.Night()
            )
    logger.info("foresight %s: %s", done.day, done.line())
    return done
