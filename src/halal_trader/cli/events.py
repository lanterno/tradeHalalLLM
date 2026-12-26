"""`halal-trader events`: the event store's labels and what the scores knew."""

from __future__ import annotations

from typing import Any

import click

from halal_trader.cli._run import fail, run_db
from halal_trader.logging import console


@click.group("events")
def events() -> None:
    """News and filings as dated, scored, labelled events (S2 research)."""


@events.command("report")
@click.option("--threshold", default=0.85, show_default=True, help="The reactor's trigger.")
def report_cmd(threshold: float) -> None:
    """Label matured events, then show each scorer's IC against abnormal returns."""

    async def _run(engine: Any, settings: Any) -> tuple[int, list[Any], dict[str, int]]:
        from sqlalchemy import text

        from halal_trader.events.labels import label_events, report

        written = await label_events(engine)
        async with engine.connect() as conn:
            counts = {
                "events": (await conn.execute(text("SELECT count(*) FROM events"))).scalar() or 0,
                "scored": (await conn.execute(text("SELECT count(*) FROM event_scores"))).scalar()
                or 0,
            }
        return written, await report(engine, threshold=threshold), counts

    written, rows, counts = run_db(_run)
    console.print(f"{counts['events']} events, {counts['scored']} scores; {written} new label(s)")
    if not rows:
        console.print("[yellow]no labelled scores yet: horizons need sessions to elapse[/yellow]")
        return
    for r in rows:
        above = f"{r.above_abn:+.2%}" if r.above_abn is not None else "  n/a"
        below = f"{r.below_abn:+.2%}" if r.below_abn is not None else "  n/a"
        console.print(
            f"  {r.scorer:40} {r.horizon:>2}d  n={r.events:<5} IC {r.ic:+.3f}  "
            f">= {threshold:g}: {r.above} events, mean abn {above}; below: {below}"
        )


@events.command("backfill")
@click.argument("what", type=click.Choice(["news", "filings", "insiders", "eps", "all"]))
@click.option(
    "--rate",
    default=100,
    show_default=True,
    help="Alpaca requests per minute for news (the live bot shares the key's 200/min).",
)
def backfill_cmd(what: str, rate: int) -> None:
    """Fill the event store's history (resumable; finished units are skipped)."""

    async def _run(engine: Any, settings: Any) -> dict[str, int]:
        from halal_trader.compliance.sec import SecClient
        from halal_trader.data.alpaca_market import AlpacaMarketData
        from halal_trader.events import history

        sec = SecClient(settings.edgar.user_agent)
        out: dict[str, int] = {}
        try:
            companies = await history.covered_companies(engine)
            if what in ("filings", "all"):
                out["filings"] = await history.backfill_filings(engine, sec, companies)
            if what in ("insiders", "all"):
                out["insiders"] = await history.backfill_insiders(engine, sec, companies)
            if what in ("eps", "all"):
                out["eps"] = await history.backfill_eps(engine, sec, companies)
            if what in ("news", "all"):
                market = AlpacaMarketData.from_settings(
                    settings,
                    min_interval_s=60.0 / max(rate, 1),
                )
                try:
                    symbols = await history.covered_symbols(engine)
                    out["news"] = await history.backfill_news(engine, market, symbols=symbols)
                finally:
                    await market.aclose()
        finally:
            await sec.aclose()
        return out

    for name, n in run_db(_run).items():
        console.print(f"{name}: {n} new")


@events.group("filings")
def filings_group() -> None:
    """The SEC filings in the event store."""


def _delta(seconds: int) -> str:
    """A time difference as +4h00m00s (0s when there is none)."""
    if seconds == 0:
        return "0s"
    sign = "+" if seconds > 0 else "-"
    h, rest = divmod(abs(seconds), 3600)
    m, s = divmod(rest, 60)
    return f"{sign}{h}h{m:02d}m{s:02d}s"


_DELTAS_SHOWN = 12


@filings_group.command("fix-times")
@click.option("--start", type=click.DateTime(["%Y-%m-%d"]), default="2016-01-01", show_default=True)
@click.option(
    "--end", type=click.DateTime(["%Y-%m-%d"]), default=None, help="Last day [default: today]."
)
@click.option("--limit", type=click.IntRange(min=1), default=None, help="At most N filings.")
def filings_fix_times_cmd(start: Any, end: Any, limit: int | None) -> None:
    """Restamp stored 8-Ks at their EDGAR header's acceptance time (resumable).

    The submissions JSON's time is hours late for about a third of filings.
    One EDGAR request per filing, at EDGAR's pace (about 7 a second): the
    history from 2016 takes about 7 hours. Finished filings are skipped,
    so an interrupted run picks up where it stopped; a row stored since
    under a second symbol takes its filing's corrected time, unrequested.
    """
    import httpx

    from halal_trader.compliance.sec import SecClient, SecUnavailable
    from halal_trader.market_hours import today_eastern

    last = end.date() if end is not None else today_eastern()

    async def _run(engine: Any, settings: Any) -> Any:
        from halal_trader.events.history import correct_filing_times

        sec = SecClient(settings.edgar.user_agent)
        try:
            return await correct_filing_times(
                engine, sec, start=start.date(), end=last, limit=limit
            )
        finally:
            await sec.aclose()

    try:
        times = run_db(_run)
    except (SecUnavailable, httpx.HTTPStatusError) as e:
        # What was read before is kept; a 403 is EDGAR's rate block (10 minutes).
        fail(f"EDGAR stopped answering ({e}); run it again to resume")
    console.print(
        f"{start:%Y-%m-%d}..{last}: {times.checked} filing(s) read, {times.corrected} "
        f"corrected ({times.rows} row(s)), {times.missing} without a header; "
        f"{times.done_before} done before"
        + (f" ({times.copied} row(s) stored late since, retimed)" if times.copied else "")
    )
    if not times.deltas:
        return
    console.print("stored time minus EDGAR's header, filings:")
    common = times.deltas.most_common()
    for seconds, n in common[:_DELTAS_SHOWN]:
        console.print(f"  {_delta(seconds):>12}  {n}", markup=False, highlight=False)
    rest = common[_DELTAS_SHOWN:]
    if rest:
        console.print(f"  {len(rest)} other difference(s): {sum(n for _, n in rest)} filing(s)")


@events.group("renames")
def renames_group() -> None:
    """Renamed tickers: companies whose older news is filed under another ticker."""


@renames_group.command("seed")
def renames_seed_cmd() -> None:
    """List symbols whose first news comes over a year after their first halal screen."""
    from halal_trader.events.renames import TICKER_RENAMES, old_tickers

    async def _run(engine: Any, settings: Any) -> list[tuple[str, Any, Any]]:
        from halal_trader.events.renames import seed_candidates

        return await seed_candidates(engine)

    candidates = run_db(_run)
    console.print(f"{len(candidates)} candidate(s): first halal screen, first news, old tickers")
    for symbol, first_halal, first_news in candidates:
        olds = old_tickers(symbol)
        mapped = (
            ", ".join(f"{o} (to {TICKER_RENAMES[o][1]})" for o in olds)
            if olds
            else "[yellow]unmapped[/yellow]"
        )
        console.print(f"  {symbol:6} {first_halal}  {str(first_news or 'no news'):10}  {mapped}")
    flagged = {c[0] for c in candidates}
    others = sorted({current for current, _ in TICKER_RENAMES.values()} - flagged)
    if others:
        console.print(f"also mapped (not flagged by the rule): {', '.join(others)}")


@renames_group.command("backfill")
@click.option(
    "--rate",
    default=100,
    show_default=True,
    help="Alpaca requests per minute (the live bot shares the key's 200/min).",
)
def renames_backfill_cmd(rate: int) -> None:
    """Store each old ticker's news under its current symbol (resumable)."""
    from halal_trader.events.renames import RenamedNewsError

    async def _run(engine: Any, settings: Any) -> int:
        from halal_trader.data.alpaca_market import AlpacaMarketData
        from halal_trader.events.renames import backfill_renamed_news

        # The client paces every request, each page included.
        market = AlpacaMarketData.from_settings(settings, min_interval_s=60.0 / max(rate, 1))
        try:
            return await backfill_renamed_news(engine, market)
        finally:
            await market.aclose()

    try:
        written = run_db(_run)
    except RenamedNewsError as e:
        fail(str(e))
    console.print(f"renamed-ticker news: {written} new event(s)")


@events.group("aliases")
def aliases_group() -> None:
    """The names the story builder's entity check accepts for each symbol."""


@aliases_group.command("build")
@click.option(
    "--force",
    is_flag=True,
    help="Build even though months of renamed-ticker news are missing.",
)
def aliases_build_cmd(force: bool) -> None:
    """Learn every symbol's aliases and store them (replaces this builder version's)."""
    from halal_trader.events.renames import RenamedNewsError

    async def _run(engine: Any, settings: Any) -> tuple[int, str]:
        from halal_trader.data.alpaca_market import AlpacaMarketData
        from halal_trader.events.aliases import alias_sha, build_aliases

        market = AlpacaMarketData.from_settings(settings)
        try:
            rows = await build_aliases(engine, market, force=force)
        finally:
            await market.aclose()
        return rows, await alias_sha(engine)

    try:
        rows, sha = run_db(_run)
    except RenamedNewsError as e:
        fail(f"{e} (or pass --force)")
    console.print(f"{rows} alias row(s) stored; alias_sha {sha}")


@events.group("stories")
def stories_group() -> None:
    """The news engine's stories: one symbol's news and 8-Ks of one reaction session."""


@stories_group.command("build")
@click.option("--start", type=click.DateTime(["%Y-%m-%d"]), required=True)
@click.option("--end", type=click.DateTime(["%Y-%m-%d"]), required=True)
@click.option(
    "--force",
    is_flag=True,
    help=(
        "Build even though renamed-ticker news is missing, no alias is stored, "
        "or news is not parsed by the current earnings extractor."
    ),
)
def stories_build_cmd(start: Any, end: Any, force: bool) -> None:
    """Build every story with its reaction session in [start, end] (replaces those rows)."""
    from halal_trader.events.stories import StoriesNotReady

    async def _run(engine: Any, settings: Any) -> tuple[int, dict[str, int], dict[str, str]]:
        from collections import Counter

        from halal_trader.events.stories import build_range, pins

        counters: Counter[str] = Counter()
        written = await build_range(
            engine, start=start.date(), end=end.date(), force=force, counters=counters
        )
        return written, dict(counters), await pins(engine)

    try:
        written, counters, pinned = run_db(_run)
    except StoriesNotReady as e:
        fail(f"{e} (or pass --force)")
    console.print(f"{written} story(ies) stored for {start:%Y-%m-%d}..{end:%Y-%m-%d}")
    console.print("items read: " + ", ".join(f"{k} {v}" for k, v in sorted(counters.items())))
    console.print("pins: " + ", ".join(f"{k} {v}" for k, v in pinned.items()))
    if force:
        console.print(
            "forced: the range is not marked complete, so `events stories counts` refuses it"
        )


@stories_group.command("counts")
@click.option("--start", type=click.DateTime(["%Y-%m-%d"]), default="2016-10-03")
@click.option("--end", type=click.DateTime(["%Y-%m-%d"]), default="2024-12-31")
def stories_counts_cmd(start: Any, end: Any) -> None:
    """Stories by close type and NSN, per year and window: all, PRIMARY, Technology.

    Only over sessions a complete `events stories build` covers."""
    from halal_trader.events.stories import StoriesNotReady, counts_table

    async def _run(engine: Any, settings: Any) -> Any:
        from halal_trader.events.stories import count_stories

        return await count_stories(engine, start=start.date(), end=end.date())

    try:
        counts = run_db(_run)
    except StoriesNotReady as e:
        fail(str(e))
    for line in counts_table(counts, start=start.date(), end=end.date()):
        console.print(line, markup=False, highlight=False)


@events.command("extract")
@click.option(
    "--drop-superseded",
    is_flag=True,
    help=(
        "Then delete the facts every other v4 parser stored. Only from the parser the "
        "fleet runs: from any other, this deletes the facts the bot reads."
    ),
)
def extract_cmd(drop_superseded: bool) -> None:
    """Read earnings results and guidance vs consensus out of stored headlines.

    Adds this parser's facts and keeps every other label's; the evening refresh
    deletes the superseded ones. After a parser deploy, run it with
    --drop-superseded in the fleet's container straight away, outside market
    hours: until it runs, the readers see no facts (docs/DEPLOY.md)."""

    async def _run(engine: Any, settings: Any) -> tuple[int, int | None]:
        from halal_trader.events import earnings_parse

        stored = await earnings_parse.extract_all(engine)
        if not drop_superseded:
            return stored, None
        return stored, await earnings_parse.drop_superseded(engine)

    stored, dropped = run_db(_run)
    console.print(f"{stored} earnings fact(s) extracted")
    if dropped is not None:
        console.print(f"{dropped} superseded fact row(s) deleted")


def _research_meter(engine: Any, settings: Any) -> None:
    """Meter this CLI process's LLM calls into the research pool (core/llm/spend.py)."""
    from halal_trader.core.llm import spend

    spend.install(spend.research_meter(engine, settings))


@events.command("cutoff-probe")
@click.option("--start", type=click.DateTime(["%Y-%m-%d"]), default="2024-01-01")
@click.option("--end", type=click.DateTime(["%Y-%m-%d"]), default="2026-09-30")
@click.option("--per-month", default=10, show_default=True)
def cutoff_probe_cmd(start: Any, end: Any, per_month: int) -> None:
    """Find the LLM's training cutoff: its recall of reported EPS, by filing month."""

    async def _run(engine: Any, settings: Any) -> list[Any]:
        from halal_trader.core.llm import create_classifier_llm
        from halal_trader.events.llm_cutoff import probes, run

        _research_meter(engine, settings)
        items = await probes(engine, start=start.date(), end=end.date(), per_month=per_month)
        return await run(create_classifier_llm(settings), items)

    for m in run_db(_run):
        bar = "#" * m.correct
        console.print(
            f"  {m.month:%Y-%m}  asked {m.asked:2}  answered {m.answered:2}  "
            f"correct {m.correct:2}  {bar}"
        )


@events.command("llm-score")
@click.option("--max-pairs", default=200_000, show_default=True, help="Stop after this many.")
def llm_score_cmd(max_pairs: int) -> None:
    """Score post-cutoff company headlines with the LLM, in batches (research budget)."""

    async def _run(engine: Any, settings: Any) -> int:
        from halal_trader.core.llm import create_classifier_llm
        from halal_trader.events.llm_score import score_all

        _research_meter(engine, settings)
        return await score_all(
            create_classifier_llm(settings),
            engine,
            model=settings.llm.classifier_model,
            max_pairs=max_pairs,
        )

    console.print(f"{run_db(_run)} headline/symbol pairs scored")
