"""What the screen would say, before it decides anything. Nothing here is stored: the
bots go on reading the screen on file.

``preview`` screens the names of the newest stored screen again, as of its own
day, with the code and the fund lists of today, and compares. So a new rule, or a
name added to ``exclusions``, can be read as a list of companies first. Listed is each
whose verdict changes, and each whose answer to a person does though its verdict stays: a
foreign company that passes is still ``doubtful`` to the bots (compliance/foreign.py).

``look`` judges a few names as the next screen would. A screen of a few names must
never be stored: it would be the newest, and every stock not in it would stop being
halal.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, replace
from datetime import date
from typing import Any, Final

from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncEngine

from halal_trader.compliance.aaoifi import ScreenResult
from halal_trader.compliance.boards import boards_at
from halal_trader.compliance.foreign import held_back
from halal_trader.compliance.fund_lists import FundHouses, Kept, read_lists
from halal_trader.compliance.plain import read
from halal_trader.compliance.runner import assess, company_map, stored_peers
from halal_trader.compliance.sec import SecClient
from halal_trader.halal import strict
from halal_trader.market_hours import today_eastern

HELD_BACK: Final = "passes, held back"


@dataclass(frozen=True, slots=True)
class Change:
    symbol: str
    before: str  # verdict on file, or HELD_BACK
    after: str
    was: str  # each in plain words (compliance/plain.py)
    now: str


@dataclass(frozen=True, slots=True)
class Preview:
    as_of: date
    screened: int
    halal: tuple[int, int]  # passes before and after
    held_back: tuple[int, int]  # foreign companies that pass and no bot buys, the same way
    changes: list[Change]  # by what they were, then what they become
    problems: list[str]  # fund lists that could not be taken


async def _on_file(engine: AsyncEngine, as_of: date) -> dict[str, Any]:
    async with engine.connect() as conn:
        rows = await conn.execute(
            text(
                "SELECT symbol, verdict, reasons, metrics FROM halal_screen_current "
                "WHERE as_of = :d ORDER BY symbol"
            ),
            {"d": as_of},
        )
        return {r.symbol: r for r in rows}


def _verdict(row: Any) -> str:
    return HELD_BACK if held_back(row.verdict, row.reasons) else str(row.verdict)


async def preview(sec: SecClient, houses: FundHouses, engine: AsyncEngine, kept: Kept) -> Preview:
    as_of = await strict.newest_screen(engine)
    if as_of is None:
        raise RuntimeError("no screen on file to compare with")
    before = await _on_file(engine, as_of)
    # The houses publish only their newest day, which is after the screen's: the lists
    # are judged as today's, then stand in for the screen's own day.
    lists, problems = await read_lists(houses, engine, today_eastern(), kept)
    lists = {fund: replace(got, day=min(got.day, as_of)) for fund, got in lists.items()}
    boards = await boards_at(sec, engine, as_of, lists=lists, kept=kept)
    run = await assess(sec, engine, list(before), as_of, boards=boards)
    changes = []
    for r in run.results:
        old = before[r.symbol]
        was = read(old.verdict, old.reasons, old.metrics)
        now = read(r.verdict, r.reasons, {**r.metrics, **r.said()})
        if _verdict(r) != _verdict(old) or now.state != was.state:
            changes.append(Change(r.symbol, _verdict(old), _verdict(r), was.why, now.why))
    return Preview(
        as_of,
        len(run.results),
        (
            sum(1 for r in before.values() if r.verdict == "halal"),
            sum(1 for r in run.results if r.verdict == "halal"),
        ),
        (
            sum(1 for r in before.values() if _verdict(r) == HELD_BACK),
            sum(1 for r in run.results if _verdict(r) == HELD_BACK),
        ),
        sorted(changes, key=lambda c: (c.before, c.after, c.symbol)),
        problems,
    )


async def look(
    sec: SecClient,
    houses: FundHouses,
    engine: AsyncEngine,
    kept: Kept,
    symbols: Sequence[str],
) -> tuple[list[ScreenResult], list[str]]:
    """``symbols`` as a screen of today would judge them, beside the other names of the
    newest screen (they size the funds' ranges); and the lists that could not be taken."""
    today = today_eastern()
    newest = await strict.newest_screen(engine)
    lists, problems = await read_lists(houses, engine, today, kept)
    boards = await boards_at(sec, engine, today, lists=lists, kept=kept)
    companies = await company_map(sec, engine)
    peers = await stored_peers(engine, companies, newest, symbols) if newest else None
    run = await assess(sec, engine, symbols, today, peers=peers, boards=boards)
    return run.results, problems
