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
def agent_status() -> None:
    """What every book holds, and how they compare."""

    async def work(engine: Any, settings: Any) -> None:
        from sqlalchemy import text

        from halal_trader.agent.score import score
        from halal_trader.core import drawdown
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
        s = await score(engine)
        if s.since is None:
            console.print("No full day yet.")
            return
        console.print(f"Since {s.since} ({s.days} sessions):")
        for x in s.lines:
            console.print(
                f"  {x.name:12} {x.return_pct:+7.2f}%   worst fall {x.worst_fall_pct:.2f}%"
            )
        for t in s.trades:
            console.print(
                f"  {t.book}: {t.closed} closed ({t.won} won, mean {t.mean_pct}%), {t.open} open, "
                f"{t.sessions} sessions ({t.failed_sessions} failed), ${t.cost_usd:.2f}"
            )
        if s.pairs:
            console.print(
                f"  Agents less their twins since {s.pairs.since} ({s.pairs.days} sessions): "
                f"{', '.join(f'{g:+.2f}' for g in s.pairs.gaps)} points; mean {s.pairs.mean:+.2f}, "
                f"{s.pairs.ahead} of {len(s.pairs.gaps)} ahead"
            )
        if not s.enough_days:
            console.print("  Too few sessions to say anything about skill.")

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
