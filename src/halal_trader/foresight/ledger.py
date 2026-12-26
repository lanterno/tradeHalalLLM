"""Where ideas and forecasts are written down, before anyone knows how they did.

Both go to ``quant_trials``, the project's one ledger of things tried, which is
append-only here: an idea is judged against everything that sat the exam before
it, and a forecast is the row written the night it was made. Nothing in this file
updates a row, and no forecast is taken once the session it speaks about has opened.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime
from typing import Any, Final

from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncEngine

from halal_trader.db.repos.quant_trials import QuantTrialRepoImpl
from halal_trader.market_hours import MARKET_OPEN, MARKET_TZ, next_trading_day, now_eastern

PREFIX: Final = "foresight."
IDEA: Final = "foresight_idea"
FORECAST: Final = "foresight_forecast"
WISH: Final = "foresight_wish"
ON_PAPER: Final = "on paper"
TOLD: Final = "foresight_inputs"

# Which state of the inputs an idea was examined on or a forecast made from. Every row has
# the number (none: 1). Raised only when the same field would now hold another figure, and
# then the first night writes what changed into the ledger. What was buried stays buried.
INPUTS: Final = 2
CHANGED: Final = (
    "results days known the evening they are filed, not up to eight days later",
    "results days taken from the quarterly report where it came before the 8-K, and given to "
    "every share class; missing, not 999, where none are on file",
    "surprise missing once a newer report is out or after 80 sessions",
    "sales_growth missing without a figure from about a year before",
    "insider fields count different people, and sales under a plan too, in every year",
    "news_burst from one publisher at a time, and only headlines that name the company",
    "the 5-dollar rule on the price as traded, one row a company, no bars of the old DLPH",
    "the night starts once the evening's news and filings are stored",
)


@dataclass(frozen=True, slots=True)
class Idea:
    name: str
    formula: str
    hold: int
    hunch: str
    why_missed: str
    author: str
    verdict: str = ""
    learn: dict[str, Any] | None = None
    written: str = ""  # as its author wrote it, where it builds on earlier ideas
    builds_on: tuple[str, ...] = ()


async def past_ideas(engine: AsyncEngine, *, newest: int = 1000) -> list[Idea]:
    """Newest first."""
    async with engine.connect() as conn:
        rows = await conn.execute(
            text(
                "SELECT name, config, metrics, verdict FROM quant_trials WHERE kind = :k "
                "ORDER BY id DESC LIMIT :n"
            ),
            {"k": IDEA, "n": newest},
        )
        return [
            Idea(
                name=r.name.removeprefix(PREFIX),
                formula=str(r.config.get("formula", "")),
                hold=int(r.config.get("hold", 0)),
                hunch=str(r.config.get("hunch", "")),
                why_missed=str(r.config.get("why_missed", "")),
                author=str(r.config.get("author", "")),
                verdict=r.verdict or "",
                learn=(r.metrics or {}).get("learn"),
                written=str(r.config.get("written", "")),
                builds_on=tuple(r.config.get("builds_on", ())),
            )
            for r in rows
        ]


async def sat_the_test(engine: AsyncEngine) -> int:
    """How many have been shown the test years: what the next one's bar is set by."""
    async with engine.connect() as conn:
        return int(
            (
                await conn.execute(
                    text("SELECT count(*) FROM quant_trials WHERE kind = :k AND metrics ? 'test'"),
                    {"k": IDEA},
                )
            ).scalar_one()
        )


async def record_idea(
    engine: AsyncEngine, idea: Idea, grades: dict[str, Any], *, through: date, verdict: str
) -> int:
    return await QuantTrialRepoImpl(engine).record_trial(
        name=f"{PREFIX}{idea.name}"[:200],
        kind=IDEA,
        config={
            "formula": idea.formula,
            "hold": idea.hold,
            "hunch": idea.hunch,
            "why_missed": idea.why_missed,
            "author": idea.author,
            "inputs": INPUTS,
            **({"written": idea.written, "builds_on": idea.builds_on} if idea.builds_on else {}),
        },
        window=f"2016-01-01..{through}",
        metrics=grades,
        criterion="rank correlation past the bar for the number tried, and its top ten ahead of "
        "the average halal name after costs: in the learning years, then the test years, then once "
        "in the sealed ones",
        verdict=verdict,
    )


async def record_wish(engine: AsyncEngine, wish: str, through: date) -> None:
    """Data an inventor asked for: a person decides whether to go and get it."""
    await QuantTrialRepoImpl(engine).record_trial(
        name=f"{PREFIX}wish", kind=WISH, config={"wish": wish}, window=through.isoformat()
    )


async def note_inputs(engine: AsyncEngine, day: date) -> None:
    """Say once, on the first night made from them, what is different about these inputs."""
    name = f"{PREFIX}inputs.{INPUTS}"
    async with engine.connect() as conn:
        told = await conn.execute(
            text("SELECT 1 FROM quant_trials WHERE kind = :k AND name = :n"),
            {"k": TOLD, "n": name},
        )
        if told.first() is not None:
            return
    await QuantTrialRepoImpl(engine).record_trial(
        name=name,
        kind=TOLD,
        config={"inputs": INPUTS, "changed": list(CHANGED), "from": day.isoformat()},
        window=day.isoformat(),
    )


class TooLate(RuntimeError):
    """The session a forecast would speak about has already opened."""


def in_time(day: date) -> bool:
    """Whether a forecast from ``day``'s close can still be one: its first trade is at the
    next session's open."""
    return now_eastern() < datetime.combine(next_trading_day(day), MARKET_OPEN, MARKET_TZ)


async def record_forecast(
    engine: AsyncEngine,
    forecaster: str,
    day: date,
    hold: int,
    scores: dict[str, float],
    **more: Any,
) -> bool:
    """False when tonight's is already written: the first one stands."""
    if not in_time(day):
        raise TooLate(f"the session after {day} has opened")
    async with engine.connect() as conn:
        there = (
            await conn.execute(
                text('SELECT 1 FROM quant_trials WHERE kind = :k AND name = :n AND "window" = :w'),
                {"k": FORECAST, "n": f"{PREFIX}{forecaster}.{hold}", "w": day.isoformat()},
            )
        ).first()
    if there or not scores:
        return False
    await QuantTrialRepoImpl(engine).record_trial(
        name=f"{PREFIX}{forecaster}.{hold}",
        kind=FORECAST,
        config={"forecaster": forecaster, "hold": hold, "inputs": INPUTS},
        window=day.isoformat(),
        metrics={"scores": scores, **more},
    )
    return True


async def forecasts(engine: AsyncEngine) -> dict[tuple[str, int], dict[date, dict[str, float]]]:
    """(forecaster, hold) -> the day it was made -> symbol -> score."""
    out: dict[tuple[str, int], dict[date, dict[str, float]]] = {}
    async with engine.connect() as conn:
        for r in await conn.execute(
            text(
                "SELECT config, \"window\" AS day, metrics->'scores' AS scores FROM quant_trials "
                "WHERE kind = :k ORDER BY id"
            ),
            {"k": FORECAST},
        ):
            key = (str(r.config["forecaster"]), int(r.config["hold"]))
            out.setdefault(key, {})[date.fromisoformat(r.day)] = {
                s: float(x) for s, x in r.scores.items()
            }
    return out
