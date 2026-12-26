"""`halal-trader ledger`: the broker's record of fills and equity (execution/ledger.py)."""

from __future__ import annotations

from datetime import date
from typing import Any

import click

from halal_trader.cli._run import fail, run_db
from halal_trader.logging import console


@click.group("ledger")
def ledger() -> None:
    """Broker-truth ledger: Alpaca's fills and equity, and our books against them."""


@ledger.command("sync")
def sync_cmd() -> None:
    """Copy every account's new Alpaca activities and recent daily equity into the ledger
    (the after-close job's own sync)."""

    async def _run(engine: Any, settings: Any) -> None:
        from halal_trader.execution.ledger import sync_accounts
        from halal_trader.portfolio.core_account import broker_accounts

        for name, r in (await sync_accounts(engine, broker_accounts(settings))).items():
            console.print(
                f"{name}: activities {r.activities_fetched} fetched, {r.activities_new} new; "
                f"equity days: {r.equity_days}"
            )

    run_db(_run)


@ledger.command("reconcile")
@click.option(
    "--day", type=click.DateTime(["%Y-%m-%d"]), default=None, help="ET date (default today)."
)
def reconcile_cmd(day: object) -> None:
    """Compare one day's broker fills with the fills the bot recorded."""

    async def _run(engine: Any, settings: Any) -> int:
        from halal_trader.execution.ledger import reconcile_fills
        from halal_trader.market_hours import today_eastern

        when: date = day.date() if day is not None else today_eastern()  # type: ignore[attr-defined]
        rec = await reconcile_fills(engine, when)
        if rec.clean:
            console.print(f"[green]{rec.day}: {rec.broker_fills} broker fills, books agree[/green]")
            return 0
        console.print(f"[red]{rec.day}: {len(rec.drifts)} difference(s)[/red]")
        for d in rec.drifts:
            console.print(
                f"  {d.symbol:6} {d.side:4}  broker {d.broker_qty:>10g}  "
                f"recorded {d.recorded_qty:>10g}  diff {d.difference:+g}"
            )
        return 1

    raise SystemExit(run_db(_run))


@ledger.command("performance")
@click.option(
    "--account",
    default=None,
    help="The account's name in the ledger: paper, live, core, core-live or agent (default: "
    "the day-trader's configured one).",
)
@click.option(
    "--since",
    type=click.DateTime(["%Y-%m-%d"]),
    default=None,
    help="The close to measure from (default: the last before our first trade there).",
)
@click.option("--until", type=click.DateTime(["%Y-%m-%d"]), default=None, help="Last day.")
def performance_cmd(account: str | None, since: object, until: object) -> None:
    """One account's performance from broker equity alone (net of deposits)."""

    async def _run(engine: Any, settings: Any) -> None:
        from halal_trader.core.repair import repair
        from halal_trader.execution.ledger import ACCOUNT_NOTES, own_start, performance
        from halal_trader.portfolio.core_account import (
            AGENT,
            BROKER_ACCOUNTS,
            CORE_ACCOUNTS,
            day_trader_account,
        )

        name = account or day_trader_account(settings.alpaca.paper_trade)
        if name not in BROKER_ACCOUNTS:
            fail(f"an account is one of {', '.join(BROKER_ACCOUNTS)}")
        start: date | None = (
            since.date()  # type: ignore[attr-defined]
            if since is not None
            else await own_start(engine, name)
        )
        end: date | None = until.date() if until is not None else None  # type: ignore[attr-defined]
        console.print(f"[bold]Account {name}[/bold]")
        if note := ACCOUNT_NOTES.get(name):
            console.print(note)
        p = await performance(engine, account=name, start=start, end=end)
        if p is None:
            console.print(
                "[yellow]Fewer than two equity days on record; run `ledger sync`.[/yellow]"
            )
            return
        _print_performance(p)
        mark = repair(settings)
        if name in CORE_ACCOUNTS:
            return  # it follows a rule, and reads none of the repaired inputs
        console.print(mark.line("agent" if name == AGENT else "day-trader"))
        if mark.on is None or not p.first_day < mark.on <= p.last_day:
            return
        # The days after are measured from the last close before.
        from halal_trader.market_hours import previous_trading_day

        eve = previous_trading_day(mark.on)
        for side, a, b in (("Before", start, eve), ("After", eve, end)):
            part = await performance(engine, account=name, start=a, end=b)
            console.print(f"[bold]{side} the repair[/bold]" + ("" if part else ": too few days"))
            if part:
                _print_performance(part)

    run_db(_run)


def _print_performance(p: Any) -> None:
    sharpe = f"{p.sharpe:.2f}" if p.sharpe is not None else "n/a"
    console.print(
        f"{p.first_day} -> {p.last_day}  ({p.days} trading days)\n"
        f"  equity        ${p.start_equity:,.2f} -> ${p.end_equity:,.2f}\n"
        f"  total return  {p.total_return:+.2%}   annualized {p.annualized_return:+.2%}\n"
        f"  volatility    {p.annualized_volatility:.2%} annualized   Sharpe {sharpe}\n"
        f"  max drawdown  {p.max_drawdown:.2%}\n"
        f"  best / worst  {p.best_day:+.2%} / {p.worst_day:+.2%}"
    )
