"""``halal-trader agent``: the trading agent (agent/), on paper."""

from __future__ import annotations

from typing import Any

import click

from halal_trader.cli._run import fail, run_db
from halal_trader.logging import console


@click.group("agent")
def agent() -> None:
    """The trading agent: looks with tools, holds for days, on its own paper account."""


@agent.command("start")
def agent_start() -> None:
    """Run the agents and their twins (the trader-agent container's command)."""

    async def work(engine: Any, settings: Any) -> None:
        from halal_trader.agent.runner import serve
        from halal_trader.core.observability import set_service

        set_service("agent")
        await serve(engine, settings)

    run_db(work)


@agent.command("rehearse")
@click.option("--twin", is_flag=True, help="Without the research tools.")
@click.option("--equity", default=100_000.0, show_default=True, help="Pretend dollars.")
def agent_rehearse(twin: bool, equity: float) -> None:
    """One session with simulated fills, at any hour: sends no order, but calls the model."""

    async def work(engine: Any, settings: Any) -> None:
        from halal_trader.agent.runner import rehearse

        row = await rehearse(engine, settings, twin=twin, equity=equity)
        await _show(engine, row.id)

    run_db(work)


@agent.command("status")
@click.option(
    "--terms",
    is_flag=True,
    help="Also price every order at the whole market's average in its minute, and count "
    "dividends (reads Alpaca).",
)
def agent_status(terms: bool) -> None:
    """What every book holds, and how they compare."""

    async def work(engine: Any, settings: Any) -> None:
        from sqlalchemy import text

        from halal_trader.agent.score import even_terms, score
        from halal_trader.core import drawdown
        from halal_trader.core.repair import repair
        from halal_trader.portfolio.core_account import AGENT_BOOKS

        async with engine.connect() as conn:
            for book in AGENT_BOOKS:
                console.print(f"[bold]{book}[/bold]")
                rows = await conn.execute(
                    text(
                        "SELECT symbol, quantity, entry_price, stop_loss, opened_at, thesis "
                        "FROM agent_positions WHERE book = :b AND closed_at IS NULL ORDER BY symbol"
                    ),
                    {"b": book},
                )
                for p in rows:
                    console.print(
                        f"  {p.symbol}: {p.quantity:g} at ${p.entry_price:,.2f} since "
                        f"{p.opened_at:%Y-%m-%d}, stop ${p.stop_loss:,.2f}. {p.thesis}"
                    )
                trip = await drawdown.get_trip(engine, book)
                if trip["tripped"]:
                    console.print(f"  [red]NOT BUYING[/red]: {trip['reason']}")
        _print_score(await score(engine), settings.agent)
        if not terms:
            console.print("  For the pairs on even terms (fills, dividends): --terms")
            return
        market = _market(settings)
        try:
            for period in repair(settings).periods():
                if (even := await even_terms(engine, market, period)) is not None:
                    _print_even(period.name, even)
        finally:
            await market.aclose()

    run_db(work)


@agent.command("show")
@click.argument("session_id", type=int, required=False)
def agent_show(session_id: int | None) -> None:
    """One session step by step (the newest when no id is given)."""

    async def work(engine: Any, settings: Any) -> None:
        await _show(engine, session_id)

    run_db(work)


@agent.command("resume")
@click.argument("book")
def agent_resume(book: str) -> None:
    """Reset a book's drawdown breaker (agent, agent-twin, or a copy such as agent-2)."""

    async def work(engine: Any, settings: Any) -> None:
        from halal_trader.core import drawdown
        from halal_trader.portfolio.core_account import AGENT_BOOKS

        if book not in AGENT_BOOKS:
            fail(f"a book is one of {', '.join(AGENT_BOOKS)}")
        reset = await drawdown.resume(engine, book, resumed_by="cli")
        console.print("reset; its peak starts over today" if reset else "it was not tripped")

    run_db(work)


def _signed(x: float | None) -> str:
    return "      -" if x is None else f"{x:+6.2f}%"


def _print_score(s: Any, limits: Any) -> None:
    if s.since is None:
        console.print("No full day yet.")
        return
    console.print(s.repair.line("agent"))
    for part in s.parts:
        _print_part(part)
    if s.stop_pct:
        most = min(1.0, limits.max_heat_pct / (s.stop_pct / 100))
        console.print(
            f"  No book can be fully invested. What it would lose if every stop were hit may be "
            f"{limits.max_heat_pct:.0%} of its equity at most, and a buy's stop has been "
            f"{s.stop_pct:.1f}% under its price on average: about {most:.0%} invested, in "
            f"{limits.max_positions} stocks at most. A stock that rises above its stop uses more "
            "of that limit. SPUS is always 100% invested."
        )
    if not s.enough_days:
        console.print("  Too few sessions to say anything about skill.")


def _print_part(part: Any) -> None:
    title = {"all": "All days", "before": "Before the repair", "after": "After the repair"}
    console.print(
        f"[bold]{title[part.name]}[/bold]: {part.since} to {part.through}, {part.days} sessions"
    )
    for x in part.indexes:
        console.print(
            f"  {x.name:12} {_signed(x.return_pct)}   without dividends {_signed(x.price_pct)}, "
            f"from the first day's open {_signed(x.from_open_pct)}, worst fall "
            f"{x.worst_fall_pct:.2f}%"
        )
    if part.core:
        console.print(
            f"  {part.core.name:12} {_signed(part.core.return_pct)}   worst fall "
            f"{part.core.worst_fall_pct:.2f}%"
        )
    for b in part.books:
        console.print(
            f"  {b.name:12} {_signed(b.return_pct)}   worst fall {b.worst_fall_pct:.2f}%, "
            f"{b.invested_pct:.0f}% invested, {_signed(b.on_invested_pct).strip()} on the money at "
            f"work; SPUS held as much {_signed(b.spus_as_invested_pct).strip()} to "
            f"{_signed(b.spus_with_buys_pct).strip()}, held whole "
            f"{_signed(b.spus_pct).strip()} (since {b.since})"
        )
    console.print(
        "  SPUS held as much: first in the share a book held at the close before, then with each "
        "day's buys counted from that morning. The fair figure lies between, so a gap inside "
        "that range says nothing."
    )
    for t in part.trades:
        mean = "-" if t.mean_pct is None else f"{t.mean_pct:+.2f}%"
        console.print(
            f"  {t.book}: {t.closed} closed ({t.won} won, mean {mean}), {t.open} open, "
            f"{t.sessions} sessions ({t.failed_sessions} failed), ${t.cost_usd:.2f}, prompt "
            f"{', '.join(t.prompts) or '-'}"
        )
    if p := part.pairs:
        console.print(
            f"  Agents less their twins since {p.since} ({p.days} sessions, none before "
            f"all ten books had sat down): {', '.join(f'{g:+.2f}' for g in p.gaps)} points; mean "
            f"{p.mean:+.2f}, {p.ahead} of {len(p.gaps)} ahead. The first pair's agent pays "
            "Alpaca's paper fills, its twin does not; the others are even"
        )


def _print_even(name: str, even: Any) -> None:
    console.print(f"[bold]On even terms[/bold] ({name}, since {even.since})")

    def cost(x: float | None) -> str:
        return "-" if x is None else f"{x:+.1f}"

    for t in even.terms.values():
        missing = f", {t.unmeasured} not measured" if t.unmeasured else ""
        console.print(
            f"  {t.book}: {t.buys} buys at {cost(t.buy_cost_bp)} and {t.sales} sales at "
            f"{cost(t.sale_cost_bp)} hundredths of a percent worse than the market's average that "
            f"minute{missing}, {t.fills_pct:+.2f} points in all; dividends "
            f"${t.dividends_due:,.2f} due, ${t.dividends_credited:,.2f} credited"
        )
    console.print(
        f"  Gaps as scored {', '.join(f'{g:+.2f}' for g in even.gaps)}; on even terms "
        f"{', '.join(f'{g:+.2f}' for g in even.even_gaps)} points"
    )


def _market(settings: Any) -> Any:
    """Alpaca's market data on whichever paper keys this container holds."""
    from halal_trader.data.alpaca_market import AlpacaMarketData

    a = settings.agent
    if a.enabled:
        return AlpacaMarketData(a.alpaca_api_key, a.alpaca_secret_key, paper=True)
    return AlpacaMarketData.from_settings(settings)


async def _show(engine: Any, session_id: int | None) -> None:
    from rich.markup import escape
    from sqlalchemy import text

    async with engine.connect() as conn:
        row = (
            (
                await conn.execute(
                    text(
                        "SELECT * FROM agent_sessions WHERE CAST(:i AS INT) IS NULL OR id = :i "
                        "ORDER BY id DESC LIMIT 1"
                    ),
                    {"i": session_id},
                )
            )
            .mappings()
            .first()
        )
        if row is None:
            fail("no such session")
        steps = (
            await conn.execute(
                text("SELECT * FROM agent_steps WHERE session_id = :i ORDER BY seq"),
                {"i": row["id"]},
            )
        ).all()
    console.print(
        f"[bold]Session {row['id']}[/bold] {row['book']} {row['started_at']:%Y-%m-%d %H:%M}Z "
        f"({escape(row['trigger'])}): {row['status']}, {row['turns']} turns, "
        f"${row['cost_usd']:.2f}"
    )
    for s in steps:
        if s.tool is None:
            console.print(f"[cyan]{escape(s.output or '')}[/cyan]")
            continue
        mark = "[red]![/red]" if s.is_error else ">"
        console.print(f"{mark} [bold]{s.tool}[/bold] {escape(str(s.args))} ({s.elapsed_ms} ms)")
        console.print(f"[dim]{escape((s.output or '')[:600])}[/dim]")
    if row["summary"]:
        console.print(f"[green]{escape(row['summary'])}[/green]")
    if row["error"]:
        console.print(f"[red]{escape(row['error'])}[/red]")
