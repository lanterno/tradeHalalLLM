"""``halal-trader foresight``: forecasts, ideas and the bold paper book (foresight/)."""

from __future__ import annotations

from typing import Any

import click

from halal_trader.cli._run import run_db
from halal_trader.logging import console


@click.group("foresight")
def foresight() -> None:
    """Forecasts written down before the fact, and how they did. Places no order."""


@foresight.command("status")
def foresight_status() -> None:
    """Each forecaster's record, and the bold paper book."""

    async def work(engine: Any, settings: Any) -> None:
        from halal_trader.agent.panel import load_panel
        from halal_trader.core.repair import repair
        from halal_trader.foresight import ledger, oracle, record

        made = await ledger.forecasts(engine)
        if not made:
            console.print("No forecast has been written down yet.")
            return
        panel = await load_panel(engine)
        console.print("[bold]Forecasters[/bold] (right: 50 is luck; rank correlation: 0 is luck)")
        mark = repair(settings)
        console.print(mark.line("foresight"))
        for period in mark.periods():
            # A forecast belongs to the evening it was made on: its as-of day.
            part = {
                who: kept
                for who, nights in made.items()
                if (kept := {d: x for d, x in nights.items() if period.holds(d)})
            }
            if period.name != "all":
                console.print(f"[bold]{period.name.capitalize()} the repair[/bold]")
            _print_marks(record.marks(panel, part, probabilities=frozenset({oracle.NAME})))
        for period in mark.periods():
            if period.name == "before":
                continue  # the whole book, and one begun on the repaired inputs
            nights = {
                who: {d: x for d, x in n.items() if period.holds(d)} for who, n in made.items()
            }
            since = "" if period.name == "all" else ", begun again on the repaired inputs"
            console.print(f"[bold]The bold paper book{since}[/bold]")
            _print_book(record.bold_book(panel, nights))

    run_db(work)


def _print_marks(marks: list[Any]) -> None:
    if not marks:
        console.print("  no forecast yet")
    for m in marks:
        if m.right_pct is None:
            console.print(f"  {m.forecaster}, {m.hold} sessions: {m.waiting} nights waiting")
            continue
        brier = f", Brier {m.brier} (0.25 is always saying 50)" if m.brier is not None else ""
        console.print(
            f"  {m.forecaster}, {m.hold} sessions: right {m.right_pct}% of the time, rank "
            f"correlation {m.rank_corr} over {m.nights} nights{brier}; {m.waiting} waiting"
        )


def _print_book(book: Any) -> None:
    if book.since is None:
        console.print(f"  buys at the next open: {', '.join(book.next_buys) or 'nothing'}")
        return
    console.print(
        f"  since {book.since} ({book.sessions} sessions): {100 * (book.value - 1):+.2f}%, "
        f"SPUS {100 * (book.halal - 1):+.2f}%, SPY {100 * (book.market - 1):+.2f}%"
    )
    console.print(f"  holds {', '.join(book.holds)}")


@foresight.command("ideas")
@click.option("--limit", default=20, show_default=True)
def foresight_ideas(limit: int) -> None:
    """The newest ideas and what became of them."""

    async def work(engine: Any, settings: Any) -> None:
        from rich.markup import escape

        from halal_trader.foresight import ledger

        for i in await ledger.past_ideas(engine, newest=limit):
            seen = f" (t {i.learn['rank_corr_t']:+.1f} in the learning years)" if i.learn else ""
            console.print(f"[bold]{escape(i.name)}[/bold], held {i.hold}: {i.verdict}{seen}")
            console.print(f"  {escape(i.formula)}")
            console.print(f"  [dim]{escape(i.hunch)}[/dim]")

    run_db(work)


@foresight.command("read-reports")
@click.option("--most", type=int, default=None, help="At most this many (default: all unread).")
def foresight_read_reports(most: int | None) -> None:
    """Read the annual reports on record into the domino map (about $0.40 a thousand)."""

    async def work(engine: Any, settings: Any) -> None:
        from halal_trader.compliance.sec import SecClient
        from halal_trader.core.llm import spend
        from halal_trader.core.llm.factory import create_classifier_llm
        from halal_trader.foresight.links import read_reports

        sec = SecClient(settings.edgar.user_agent)
        try:
            with spend.metered(spend.research_meter(engine, settings)):
                read, failed = await read_reports(
                    engine, sec, create_classifier_llm(settings), most=most
                )
        finally:
            await sec.aclose()
        console.print(f"{read} reports read, {failed} failed")

    run_db(work)


@foresight.command("night")
@click.option("--no-ideas", is_flag=True, help="Forecast only.")
def foresight_night(no_ideas: bool) -> None:
    """The night's work now: calls the model, places no order."""

    async def work(engine: Any, settings: Any) -> None:
        from halal_trader.agent.panel import load_panel
        from halal_trader.foresight import nightly

        done = await nightly.run(engine, settings, await load_panel(engine), invent=not no_ideas)
        console.print(f"{done.day}: {done.line()}")
        if done.ideas.wish:
            console.print(f"Data it wished for: {done.ideas.wish}")

    run_db(work)
