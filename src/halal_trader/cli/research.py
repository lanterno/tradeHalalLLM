"""`halal-trader research`: backtests that decide what earns capital (research/)."""

from __future__ import annotations

from datetime import date
from typing import Any

import click
import numpy as np

from halal_trader.cli._run import fail, run_db
from halal_trader.logging import console


@click.group("research")
def research() -> None:
    """Strategy research on the stored market data (results are biased; see each command)."""


@research.command("factor-backtest")
@click.option("--top", default=30, show_default=True, help="Names held.")
@click.option("--cost-bps", default=10.0, show_default=True, help="Cost per side, basis points.")
@click.option(
    "--since",
    type=click.DateTime(["%Y-%m-%d"]),
    default="2017-01-01",
    show_default=True,
    help="First rebalance on or after this date (needs a year of history before it).",
)
@click.option(
    "--pit",
    is_flag=True,
    help="Point-in-time eligibility: that month's liquid universe x that quarter's screen "
    "(run `data pit-universe` and `compliance screen-history` first).",
)
@click.option("--universe", default=1000, show_default=True, help="With --pit: universe size.")
def factor_backtest_cmd(top: int, cost_bps: float, since: Any, pit: bool, universe: int) -> None:
    """S1 first look: monthly top-N halal momentum + low-vol vs SPY/SPUS/HLAL."""
    from halal_trader.research.factor_backtest import (
        BIASES,
        backtest,
        benchmark_returns,
        load_prices,
        split_reused_tickers,
        stats,
    )

    schedule: Any = None

    async def _load(engine: Any, settings: Any) -> tuple[Any, set[str]]:
        nonlocal schedule

        from halal_trader.data.store import BENCHMARKS

        if pit:
            from halal_trader.market_hours import today_eastern
            from halal_trader.research.pit import pit_schedule

            schedule = await pit_schedule(
                engine, start=since.date(), end=today_eastern(), top_n=universe
            )
            if not any(schedule.eligible_from.values()):
                fail(
                    "no point-in-time eligibility: run `data pit-universe` and "
                    "`compliance screen-history` first"
                )
            prices = await load_prices(
                engine,
                sorted(schedule.universe | set(BENCHMARKS)),
                since=date(since.year - 2, 1, 1),
            )
            return prices, set()
        from halal_trader.halal import strict

        as_of = await strict.newest_screen(engine)
        halal = (
            {r.symbol for r in await strict.screen_rows(engine, as_of, halal_only=True)}
            if as_of
            else set()
        )
        if not halal:
            fail("no halal verdicts: run `compliance screen` first")
        prices = await load_prices(
            engine, sorted(halal | set(BENCHMARKS)), since=date(since.year - 2, 1, 1)
        )
        return prices, halal

    prices, halal = run_db(_load)
    prices, breaks = split_reused_tickers(prices)
    pit_from = schedule.eligible_from if schedule is not None else None
    result = backtest(
        prices,
        eligible=halal,
        top_n=top,
        cost_bps=cost_bps,
        start=since.date(),
        eligible_from=pit_from,
    )
    control = backtest(
        prices,
        eligible=halal,
        top_n=1_000_000,
        cost_bps=cost_bps,
        start=since.date(),
        eligible_from=pit_from,
    )

    def line(label: str, s: Any) -> str:
        sharpe = f"{s.sharpe:5.2f}" if s.sharpe is not None else "  n/a"
        psr = f"{s.psr:.2f}" if s.psr is not None else "n/a"
        return (
            f"  {label:18} CAGR {s.cagr:+7.2%}  vol {s.volatility:6.2%}  Sharpe {sharpe}"
            f"  PSR {psr}  maxDD {s.max_drawdown:7.2%}"
        )

    eligible_label = (
        f"point-in-time top-{universe} universe x quarterly screen"
        if schedule is not None
        else f"{len(halal)} eligible"
    )
    console.print(
        f"S1 top-{top} halal momentum+low-vol, {cost_bps:g} bps/side, {eligible_label}; "
        f"{result.days[0]} -> {result.days[-1]}, avg turnover {result.avg_turnover:.0%}/rebalance"
    )
    console.print(line("strategy", result.stats))
    console.print(line("no factor (all)", control.stats))
    for bench in ("SPY", "SPUS", "HLAL"):
        b = benchmark_returns(prices, bench, result.days)
        if b is None:  # shorter history: compare on the benchmark's own window
            col = prices.symbols.index(bench) if bench in prices.symbols else None
            if col is None:
                continue
            have = [
                i
                for i, d in enumerate(result.days)
                if not np.isnan(prices.close[prices.days.index(d), col])
            ]
            if len(have) < 60:
                continue
            days = result.days[have[0] + 1 :]
            b = benchmark_returns(prices, bench, days)
            if b is None:
                continue
            console.print(line(f"strategy (from {days[0]})", stats(result.returns[have[0] + 1 :])))
        console.print(line(bench, stats(b)))
    console.print(
        "  by year: " + "  ".join(f"{y} {r:+.1%}" for y, r in sorted(result.yearly.items()))
    )
    last = max(result.holdings) if result.holdings else None
    if last:
        console.print(f"  holdings at {last}: {', '.join(result.holdings[last])}")
    if breaks:
        console.print(
            f"  reused tickers: {len(breaks)} series cut at a 10x one-day move: "
            + ", ".join(f"{s} {d}" for s, d in breaks)
        )
    if schedule is not None:
        _judge(
            prices,
            result,
            config={
                "strategy": "s1",
                "score": "z(mom 12-1) + z(-vol 63d)",
                "rebalance": "monthly",
                "weighting": "equal",
                "top": top,
                "universe": universe,
                "cost_bps": cost_bps,
                "since": str(since.date()),
            },
        )
        console.print(f"[yellow]{schedule.bias}[/yellow]")
        return
    console.print("[yellow]Biased upward by:[/yellow] " + "; ".join(BIASES))


@research.command("pit-backtest")
@click.argument("strategy", type=click.Choice(["t3-cap", "t4-tilt", "t5-3factor"]))
@click.option("--cost-bps", default=10.0, show_default=True, help="Cost per side, basis points.")
@click.option(
    "--since",
    type=click.DateTime(["%Y-%m-%d"]),
    default="2017-01-01",
    show_default=True,
    help="First rebalance on or after this date.",
)
@click.option("--universe", default=1000, show_default=True, help="Liquidity universe size.")
def pit_backtest_cmd(strategy: str, cost_bps: float, since: Any, universe: int) -> None:
    """A pre-registered point-in-time strategy (research/strategies.py), judged vs SPUS."""
    from halal_trader.research.factor_backtest import (
        backtest_targets,
        benchmark_returns,
        split_reused_tickers,
        stats,
    )
    from halal_trader.research.strategies import STRATEGIES, TILT, TOP_N, Inputs

    async def _load(engine: Any, settings: Any) -> tuple[Any, Any, Any]:
        from halal_trader.data.fundamentals import quality_by_year
        from halal_trader.data.store import BENCHMARKS
        from halal_trader.market_hours import today_eastern
        from halal_trader.research.factor_backtest import load_prices
        from halal_trader.research.pit import pit_schedule

        schedule = await pit_schedule(
            engine, start=since.date(), end=today_eastern(), top_n=universe
        )
        if not any(schedule.eligible_from.values()):
            fail(
                "no point-in-time eligibility: run `data pit-universe` and "
                "`compliance screen-history` first"
            )
        console.print(f"[yellow]{schedule.bias}[/yellow]")
        quality = await quality_by_year(engine)
        if strategy != "t3-cap" and not quality:
            fail("no quality data: run `data fundamentals` first")
        prices = await load_prices(
            engine,
            sorted(schedule.universe | set(BENCHMARKS)),
            since=date(since.year - 2, 1, 1),
        )
        return schedule, quality, prices

    schedule, quality, prices = run_db(_load)
    prices, breaks = split_reused_tickers(prices)
    inputs = Inputs(prices, schedule.firms_from, quality)
    result = backtest_targets(
        prices, STRATEGIES[strategy](inputs), cost_bps=cost_bps, start=since.date()
    )
    console.print(
        f"{strategy}, {cost_bps:g} bps/side, point-in-time top-{universe} universe x quarterly "
        f"screen; {result.days[0]} -> {result.days[-1]}, "
        f"avg turnover {result.avg_turnover:.0%}/rebalance"
    )
    s = result.stats
    console.print(
        f"  strategy  CAGR {s.cagr:+7.2%}  vol {s.volatility:6.2%}  "
        f"Sharpe {s.sharpe or 0:5.2f}  maxDD {s.max_drawdown:7.2%}"
    )
    for bench in ("SPY", "SPUS", "HLAL"):
        b = benchmark_returns(prices, bench, result.days)
        if b is not None:
            bs = stats(b)
            console.print(f"  {bench:8}  CAGR {bs.cagr:+7.2%}  Sharpe {bs.sharpe or 0:5.2f}")
    console.print(
        "  by year: " + "  ".join(f"{y} {r:+.1%}" for y, r in sorted(result.yearly.items()))
    )
    last = max(result.holdings) if result.holdings else None
    if last:
        console.print(
            f"  {len(result.holdings[last])} held at {last}, largest: "
            + ", ".join(result.holdings[last][:15])
        )
    config: dict[str, Any] = {
        "strategy": strategy,
        "rebalance": "monthly",
        "universe": universe,
        "cost_bps": cost_bps,
        "since": str(since.date()),
        "quality": "gross profit / assets, calendar-year frame, used from May 1 next year",
    }
    if strategy == "t4-tilt":
        config["tilt"] = TILT
    if strategy == "t5-3factor":
        config["top"] = TOP_N
    if strategy != "t3-cap":
        config["score"] = "z(z(mom 12-1) + z(-vol 63d) + z(quality))"
    _judge(prices, result, config=config)
    if breaks:
        console.print(f"  reused tickers: {len(breaks)} series cut at a 10x one-day move")


def _judge(prices: Any, result: Any, *, config: dict[str, Any]) -> None:
    """Record a point-in-time run in the trials ledger and print its verdict."""
    from halal_trader.research.factor_backtest import benchmark_returns
    from halal_trader.research.ledger import BENCHMARK, CRITERION, record_backtest

    col = prices.symbols.index(BENCHMARK) if BENCHMARK in prices.symbols else None
    row = {d: i for i, d in enumerate(prices.days)}
    have = (
        [i for i, d in enumerate(result.days) if not np.isnan(prices.close[row[d], col])]
        if col is not None
        else []
    )
    if len(have) < 60:
        console.print(f"[yellow]not recorded: no {BENCHMARK} history to judge against[/yellow]")
        return
    days = result.days[have[0] + 1 :]
    bench = benchmark_returns(prices, BENCHMARK, days)
    if bench is None:
        console.print(f"[yellow]not recorded: gaps in {BENCHMARK} history[/yellow]")
        return

    async def _run(engine: Any, settings: Any) -> Any:

        return await record_backtest(
            engine,
            strategy=config["strategy"],
            config=config,
            days=days,
            returns=result.returns[have[0] + 1 :],
            benchmark=bench,
        )

    a = run_db(_run)
    if a is None:
        console.print("[yellow]not recorded: degenerate active returns[/yellow]")
        return
    color = "green" if a.verdict == "pass" else "red"
    console.print(
        f"  from {days[0]}: strategy CAGR {a.cagr:+.2%} vs {BENCHMARK} {a.benchmark_cagr:+.2%}, "
        f"tracking error {a.tracking_error:.2%}"
    )
    console.print(
        f"  [{color}]ledger: {a.verdict.upper()}[/{color}] trial #{a.trial_id}, "
        f"{a.n_trials} distinct research trials; active Sharpe vs {BENCHMARK} "
        f"{a.active_sharpe:+.2f} against a no-skill hurdle of {a.hurdle_sharpe:.2f}, "
        f"DSR {a.dsr:.2f} ({CRITERION})"
    )


@research.command("core-backtest")
@click.option("--top", default=100, show_default=True, help="Largest names held.")
@click.option("--cost-bps", default=5.0, show_default=True)
@click.option("--since", type=click.DateTime(["%Y-%m-%d"]), default="2017-01-01", show_default=True)
@click.option(
    "--sector",
    type=click.Choice(["all", "technology"]),
    default="all",
    show_default=True,
    help="Only the names each month's screen put in this sector.",
)
def core_backtest_cmd(top: int, cost_bps: float, since: Any, sector: str) -> None:
    """The core portfolio's rule, point in time: tracking and cost against SPUS.

    A description, not a trial: the core claims no edge, so it is not recorded.
    """
    from halal_trader.halal.sector_limits import TECHNOLOGY
    from halal_trader.research.factor_backtest import (
        backtest_targets,
        benchmark_returns,
        split_reused_tickers,
        stats,
    )
    from halal_trader.research.strategies import Inputs, core_banding, core_strict

    async def _load(engine: Any, settings: Any) -> tuple[Any, Any]:
        from halal_trader.data.store import BENCHMARKS
        from halal_trader.market_hours import today_eastern
        from halal_trader.research.factor_backtest import load_prices
        from halal_trader.research.pit import pit_schedule

        schedule = await pit_schedule(engine, start=since.date(), end=today_eastern(), top_n=1000)
        console.print(f"[yellow]{schedule.bias}[/yellow]")
        prices = await load_prices(
            engine,
            sorted(schedule.universe | set(BENCHMARKS)),
            since=date(since.year - 2, 1, 1),
        )
        return schedule, prices

    schedule, prices = run_db(_load)
    prices, _ = split_reused_tickers(prices)
    inputs = Inputs(prices, schedule.firms_from, {})
    for label, adjust in (
        ("monthly to target", None),
        ("banded (the core rule)", core_banding(prices.symbols)),
    ):
        r = backtest_targets(
            prices,
            core_strict(inputs, top, None if sector == "all" else TECHNOLOGY),
            cost_bps=cost_bps,
            start=since.date(),
            adjust=adjust,
        )
        spus_col = prices.symbols.index("SPUS")
        have = [
            i
            for i, d in enumerate(r.days)
            if not np.isnan(prices.close[prices.days.index(d), spus_col])
        ]
        days = r.days[have[0] + 1 :]
        b = benchmark_returns(prices, "SPUS", days)
        mine = r.returns[have[0] + 1 :]
        s, sb = stats(mine), stats(b) if b is not None else None
        te = float(np.std(mine - b, ddof=1) * np.sqrt(252)) if b is not None else float("nan")
        console.print(
            f"[bold]{label}[/bold], {sector}, top {top}, {cost_bps:g} bps: "
            f"since {days[0]} CAGR {s.cagr:+.2%} "
            f"vs SPUS {sb.cagr if sb else float('nan'):+.2%}, tracking error {te:.2%}, "
            f"avg turnover {r.avg_turnover:.1%}/month, maxDD {s.max_drawdown:.1%}"
        )


@research.command("intraday-entry")
def intraday_entry_cmd() -> None:
    """The day-trader's entry rule (intraday momentum), pre-registered on 15-minute bars.

    research/intraday_entry.py holds the rule; the result is recorded in
    quant_trials. Fetches about 800 pages of bars: run it outside market hours.
    """
    from halal_trader.research import intraday_entry as ie

    async def _run(engine: Any, settings: Any) -> tuple[Any, Any]:
        from halal_trader.data.alpaca_market import AlpacaMarketData
        from halal_trader.db.repos.quant_trials import QuantTrialRepoImpl

        market = AlpacaMarketData.from_settings(settings)
        try:
            bars, universe = await ie.load(engine, market, start=ie.TRAIN[0], end=ie.HOLDOUT[1])
        finally:
            await market.aclose()
        obs = ie.observations(bars, universe)
        table = {
            (label, group): ie.summarise(ie.window(obs, span), group)
            for label, span in (("train", ie.TRAIN), ("holdout", ie.HOLDOUT))
            for group in ie.GROUPS
        }
        result = ie.verdict(table["train", "CHASE"], table["holdout", "CHASE"])
        await QuantTrialRepoImpl(engine).record_trial(
            name="research.intraday.chase",
            kind="verdict",
            config={
                "universe": ie.UNIVERSE,
                "move": ie.MOVE,
                "volume_lookback": ie.VOLUME_LOOKBACK,
                "cost": ie.COST,
                "decisions": [ie.FIRST_DECISION, ie.LAST_DECISION],
                "bars": "15Min sip raw",
            },
            window=(
                f"train {ie.TRAIN[0]}..{ie.TRAIN[1]} | holdout {ie.HOLDOUT[0]}..{ie.HOLDOUT[1]}"
                " | 2025-01-01.. untouched"
            ),
            metrics={
                f"{label}.{group}": {
                    "n": s.observations,
                    "sessions": s.sessions,
                    "mean": s.mean,
                    "t": s.t,
                }
                for (label, group), s in table.items()
            },
            criterion=(
                "CHASE (move > +0.5% and relative volume > 1 at a 09:45-15:30 cycle, entered "
                "at T, out at the close, vs SPY, net of 10 bps): refuted if net mean < 0 with "
                "session-clustered t <= -2 in train and holdout; supported if > 0 with t >= 2 "
                "in both; else inconclusive"
            ),
            verdict=result,
        )
        return table, result

    table, result = run_db(_run)
    console.print(
        "entry at a cycle, out at the close: net excess vs SPY, mean of session means (t)"
    )
    for (label, group), s in table.items():
        console.print(
            f"  {label:<8} {group:<6} {s.mean:+.3%} (t {s.t:+.2f})  "
            f"{s.observations} entries over {s.sessions} sessions"
        )
    console.print(f"[bold]CHASE: {result}[/bold] (recorded in quant_trials)")
