"""`halal-trader core`: the strict-halal core portfolio's own account."""

from __future__ import annotations

from typing import Any

import click

from halal_trader.cli._run import fail, run_db
from halal_trader.logging import console


def _run(execute: bool, monthly: bool | None) -> Any:
    """One core run through core_executor.run, the scheduled job's own path:
    kill-switch, market clock, open orders and the live gates included.
    ``core plan`` (execute=False) reads only and records nothing."""
    from halal_trader.config import get_settings

    core = get_settings().core
    if not core.enabled:
        fail("set CORE_ALPACA_API_KEY and CORE_ALPACA_SECRET_KEY (the core's own paper account)")

    async def work(engine: Any, settings: Any) -> Any:
        from halal_trader.execution.alpaca_broker import AlpacaRestBroker
        from halal_trader.market_hours import today_eastern
        from halal_trader.portfolio import core_executor as ce

        broker = AlpacaRestBroker(core.alpaca_api_key, core.alpaca_secret_key, paper=core.paper)
        try:
            return await ce.run(
                engine,
                broker,
                settings,
                today=today_eastern(),
                execute_orders=execute,
                monthly=monthly,
                check_token=True,
            )
        finally:
            await broker.disconnect()

    return run_db(work)


def _refusal(outcome: Any) -> None:
    """Stop with the reason when a run never reached a plan."""
    if outcome.market_closed:
        fail("the market is closed: the core trades in the session only")
    if outcome.refused:
        fail("the core is not allowed to trade now:\n  - " + "\n  - ".join(outcome.refused))


def _show(p: Any) -> None:
    from halal_trader.config import get_settings

    kind = "monthly rebalance" if p.monthly else "sells of screen failures only"
    where = "paper account" if get_settings().core.paper else "[bold red]LIVE account[/bold red]"
    console.print(
        f"[bold]{p.account}[/bold] on its {where}: {kind}; equity ${p.equity:,.2f}, "
        f"cash ${p.cash:,.2f}, screen {p.screen_as_of}"
    )
    if p.halted:
        console.print(f"  [red]halted:[/red] {p.halted}")
    for note in p.notes:
        console.print(f"  note: {note}")
    for o in p.orders:
        console.print(
            f"  {o.side:4} {o.symbol:6} {o.qty:12.6f} @ ~${o.price:,.2f} "
            f"= ${o.notional:,.2f}  ({o.reason})"
        )
    if not p.orders and not p.halted:
        console.print("  nothing to trade")


@click.group("core")
def core() -> None:
    """The strict-halal core portfolio, on its own Alpaca account."""


@core.command("plan")
@click.option(
    "--monthly/--forced-only", default=None, help="Default: monthly if not yet run this month."
)
def plan_cmd(monthly: bool | None) -> None:
    """Show the orders the core would place now, without placing or recording any."""
    outcome = _run(False, monthly)
    _show(outcome.plan)


@core.command("run")
@click.option(
    "--monthly/--forced-only", default=None, help="Default: monthly if not yet run this month."
)
def run_cmd(monthly: bool | None) -> None:
    """Place the core's orders now (needs an open market).

    The scheduled job's path exactly: with the kill-switch engaged only
    screen failures are sold; nothing runs while the account has open orders;
    live money needs today's CORE_LIVE_CONFIRMATION and the paper gate.
    """
    outcome = _run(True, monthly)
    _refusal(outcome)
    _show(outcome.plan)
    console.print(f"  {len(outcome.submitted)} submitted, {len(outcome.rejected)} refused")


@core.command("readiness")
def readiness_cmd() -> None:
    """Has the core earned real money? Its live-money gate, criterion by criterion."""

    async def _run(engine: Any, settings: Any) -> Any:
        from halal_trader.market_hours import today_eastern
        from halal_trader.portfolio.readiness import check

        return await check(engine, today=today_eastern())

    r = run_db(_run)
    te = f"{r.tracking_error:.2%}" if r.tracking_error is not None else "n/a"
    gap = f"{r.gap:+.2%}" if r.gap is not None else "n/a"
    console.print(
        f"core readiness: {'[green]READY[/green]' if r.ready else '[yellow]not yet[/yellow]'} — "
        f"{r.days} days, {r.monthly_runs} monthly rebalance(s) with sells, tracking error {te}, "
        f"gap {gap}, {r.refused} refused, {r.halted} halted, {r.unfilled} unfilled, "
        f"{r.partial} partial"
    )
    for x in r.late_splits:
        console.print(
            f"  {x.symbol} split on {x.split_on}; the broker added the shares on {x.booked_on} and "
            "valued the account too low until then"
        )
    if r.tracking_error_without is not None:
        console.print(f"  tracking error without those days: {r.tracking_error_without:.2%}")
    for failure in r.failures:
        console.print(f"  - {failure}")


@core.command("slippage")
@click.option("--days", default=30, show_default=True, help="How far back, in calendar days.")
def slippage_cmd(days: int) -> None:
    """How the core's orders filled: against the arrival price and against the close."""

    async def _run(engine: Any, settings: Any) -> Any:
        from datetime import timedelta

        from halal_trader.market_hours import today_eastern
        from halal_trader.portfolio.core_account import core_account
        from halal_trader.portfolio.execution_quality import report

        today = today_eastern()
        return await report(
            engine,
            today - timedelta(days=days),
            today,
            account=core_account(settings.core.paper),
        )

    r = run_db(_run)
    if not r.orders:
        console.print(f"no core orders since {r.start}")
        return

    def bps(x: float | None) -> str:
        return "n/a" if x is None else f"{x:+.1f} bps"

    console.print(
        f"core execution {r.start} to {r.end}: {len(r.orders)} orders, {r.count('filled')} filled, "
        f"{r.count('partial')} partial, {r.count('unfilled')} unfilled; "
        f"${r.filled_notional:,.2f} traded"
    )
    console.print(
        f"  vs arrival {bps(r.vs_arrival_bps)} · vs close {bps(r.vs_close_bps)} "
        f"(the book assumes +5.0 bps)"
        + (
            f" · ${r.cost_vs_close_usd:,.2f} against trading at the close"
            if r.cost_vs_close_usd is not None
            else ""
        )
    )
    for o in r.worst():
        console.print(
            f"  {o.side} {o.symbol}: {bps(o.vs_arrival_bps)} vs arrival, "
            f"{bps(o.vs_close_bps)} vs close"
        )


@core.command("digest")
@click.option("--send", is_flag=True, help="Send it to Telegram as well as printing it.")
def digest_cmd(send: bool) -> None:
    """The weekly digest, now (it is sent automatically every Friday 17:15 New York)."""

    async def _run(engine: Any, settings: Any) -> str:
        from halal_trader.market_hours import today_eastern
        from halal_trader.notifications.digest import build

        message = await build(engine, settings, today=today_eastern())
        if send:
            from halal_trader.notifications.telegram import TelegramNotifier

            notifier = TelegramNotifier(settings.telegram.bot_token, settings.telegram.chat_id)
            await notifier.send(message)
            await notifier.close()
        return message

    console.print(run_db(_run), markup=False)
