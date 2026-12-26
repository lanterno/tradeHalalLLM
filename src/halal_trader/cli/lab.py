"""``halal-trader lab``: write the lab's stored sessions, and the two rules tested first.

The dashboard reads the lab from files in the data folder (``lab/``); its night
continues them (``lab/writer.py``). These commands start them: ``backfill``
writes the years before, ``seed`` writes down the two rules tested on
2026-12-20 and runs their test, ``status`` says what is stored.
"""

from __future__ import annotations

from datetime import date
from typing import Any

import click
from rich.console import Console

from halal_trader.cli._run import fail, run_db

console = Console()

FIRST = date(2021, 11, 15)  # five years before the last session tested, with room to spare
TESTED_ON = "2026-12-20T00:00:00+00:00"


@click.group()
def lab() -> None:
    """The rule lab: stored sessions, rules on paper (never an order)."""


@lab.command("backfill")
@click.option("--start", type=click.DateTime(["%Y-%m-%d"]), default=FIRST.isoformat())
@click.option("--end", type=click.DateTime(["%Y-%m-%d"]), default=None)
def backfill_cmd(start: Any, end: Any) -> None:
    """Write every session from START to END (default: the last one closed) not yet stored.

    Reads five-minute bars from Alpaca and news from the events table: about an
    hour for five years. Run it outside market hours.
    """
    from halal_trader.lab import writer
    from halal_trader.market_hours import previous_trading_day, today_eastern

    last = end.date() if end is not None else previous_trading_day(today_eastern())
    if start.date() > last:
        fail("start is after end")

    async def _run(engine: Any, settings: Any) -> int:
        from halal_trader.data.alpaca_market import AlpacaMarketData

        market = AlpacaMarketData.from_settings(settings)
        try:
            return await writer.backfill(
                engine,
                market,
                settings.resolve_data_dir(),
                start=start.date(),
                end=last,
                log=console.print,
            )
        finally:
            await market.aclose()

    written = run_db(_run)
    console.print(f"{written} sessions written, through {last}")


@lab.command("trim-half-days")
def trim_half_days_cmd() -> None:
    """Cut the stored half days at their 13:00 close, once, and put the paper sessions
    from the first rule's on them again. Run it outside market hours; a run cut short
    anywhere is finished by the next.

    Until December 2026 a half day was stored with the few bars that traded after its
    close, and a rule held to the close sold in them. The rules' tests are not run
    again: at most 0.16% on 8 of 1,255 sessions change no verdict.
    """
    from halal_trader.config import get_settings
    from halal_trader.lab import book, rules, writer

    data_dir = get_settings().resolve_data_dir()
    trimmed = writer.trim_half_days(data_dir)
    if not trimmed:
        console.print("Every stored half day already ends at its close.")
        return
    console.print(f"Trimmed: {', '.join(d.isoformat() for d in trimmed)}")
    starts = [book.first_paper(r) for r in rules.all_rules(data_dir)]
    if starts:
        again = book.paper_again(data_dir, min(starts))
        console.print(f"{again} paper sessions put again on the corrected files")
    writer.trim_done(data_dir)


def research_rules() -> list[Any]:
    """The two rules of 2026-12-20, as the lab writes them down, each also on tech alone
    (the research's third window, 3y tech, is a rule of its own here)."""
    from halal_trader.lab.rules import Rule

    return [
        Rule(
            id="open-gainers",
            title="Top 3 gainers at 09:50, out at noon",
            kind="rank",
            rank_by="gain",
            buy_at="09:50",
            top=3,
            sell_at="12:00",
            stop=0.0,
            filters=("floor",),
            registered_at=TESTED_ON,
            origin="research",
        ),
        Rule(
            id="open-gainers-tech",
            title="Top 3 tech gainers at 09:50, out at noon",
            kind="rank",
            rank_by="gain",
            buy_at="09:50",
            top=3,
            sell_at="12:00",
            stop=0.0,
            filters=("floor", "tech"),
            registered_at=TESTED_ON,
            origin="research",
        ),
        Rule(
            id="opening-breakout",
            title="Opening-range breakout, stocks in play",
            kind="breakout",
            registered_at=TESTED_ON,
            origin="research",
        ),
        Rule(
            id="opening-breakout-tech",
            title="Opening-range breakout, tech in play",
            kind="breakout",
            filters=("tech",),
            registered_at=TESTED_ON,
            origin="research",
        ),
    ]


@lab.command("seed")
def seed_cmd() -> None:
    """Write down the rules tested on 2026-12-20 (if absent) and run their test."""
    from halal_trader.config import get_settings
    from halal_trader.lab import book, rules

    data_dir = get_settings().resolve_data_dir()
    for rule in research_rules():
        if rules.load(data_dir, rule.id) is None:
            rules.save(data_dir, rule)
        kept = book.test(data_dir, rule)
        line = book.card(data_dir, rule)["windows"]
        console.print(f"{rule.id}: {len(kept['backtest'])} sessions; {line}")


@lab.command("status")
def status_cmd() -> None:
    """What is stored: sessions, rules, and each rule's record."""
    from halal_trader.config import get_settings
    from halal_trader.lab import book, rules, store

    data_dir = get_settings().resolve_data_dir()
    days = store.days(data_dir)
    if not days:
        console.print("No session stored yet: run `halal-trader lab backfill`.")
        return
    console.print(f"{len(days)} sessions, {days[0].stem} to {days[-1].stem}")
    for rule in rules.all_rules(data_dir):
        console.print(f"{rule.id} ({rule.origin}): {book.card(data_dir, rule)['windows']}")
