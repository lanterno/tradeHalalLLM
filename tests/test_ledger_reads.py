"""The shared reads of equity, book NAVs, snapshots and single heartbeats."""

from __future__ import annotations

from datetime import UTC, date, datetime

from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncEngine

from halal_trader.core.heartbeat import STOCK_LEDGER, beat, read_beat
from halal_trader.execution.ledger import equity_history
from halal_trader.portfolio.snapshots import read_snapshot, read_snapshots
from halal_trader.research.forward_book import latest_weights, nav_series

D1, D2, D3 = date(2026, 10, 5), date(2026, 10, 6), date(2026, 10, 7)


async def test_equity_history_skips_empty_days_and_windows(engine: AsyncEngine) -> None:
    async with engine.begin() as conn:
        for day, equity in ((D1, 0.0), (D2, 1000.0), (D3, 1010.0)):
            await conn.execute(
                text(
                    "INSERT INTO broker_equity (account, day, equity, profit_loss, "
                    "profit_loss_pct, synced_at) VALUES ('core', :d, :e, 0, 0, now())"
                ),
                {"d": day, "e": equity},
            )

    assert await equity_history(engine, "core") == [(D2, 1000.0), (D3, 1010.0)]
    assert await equity_history(engine, "core", since=D3) == [(D3, 1010.0)]
    assert await equity_history(engine, "core", through=D2) == [(D2, 1000.0)]
    assert await equity_history(engine, "paper") == []


async def test_book_navs_and_latest_weights(engine: AsyncEngine) -> None:
    assert await latest_weights(engine, "core") == {}
    async with engine.begin() as conn:
        await conn.execute(
            text(
                "INSERT INTO forward_books (name, strategy, params, created_at) "
                "VALUES ('core', 'core-strict-cap', '{}', now())"
            )
        )
        for day, nav, weights in ((D1, 1.0, '{"MSFT": 1.0}'), (D2, 1.02, '{"NVDA": 1.0}')):
            await conn.execute(
                text(
                    "INSERT INTO forward_book_days (book, day, nav, day_return, turnover, "
                    "weights, rebalance_next, recorded_at) VALUES ('core', :d, :n, 0, 0, "
                    "CAST(:w AS JSONB), false, now())"
                ),
                {"d": day, "n": nav, "w": weights},
            )

    assert await nav_series(engine, "core") == [(D1, 1.0), (D2, 1.02)]
    assert await nav_series(engine, "core", through=D1) == [(D1, 1.0)]
    assert await latest_weights(engine, "core") == {"NVDA": 1.0}


async def test_snapshots_and_a_single_beat(engine: AsyncEngine) -> None:
    taken = datetime(2026, 10, 7, 15, 0, tzinfo=UTC)
    async with engine.begin() as conn:
        await conn.execute(
            text(
                "INSERT INTO account_snapshots (account, taken_at, equity, cash, last_equity, "
                "positions) VALUES ('core', :t, 1000, 20, NULL, CAST(:p AS JSONB))"
            ),
            {"t": taken, "p": '[{"symbol": "MSFT"}]'},
        )

    snap = await read_snapshot(engine, "core")
    assert snap is not None
    assert (snap.taken_at, snap.equity, snap.cash, snap.last_equity) == (taken, 1000.0, 20.0, None)
    assert snap.positions == [{"symbol": "MSFT"}]
    assert list(await read_snapshots(engine)) == ["core"]
    assert await read_snapshot(engine, "paper") is None

    assert await read_beat(engine, STOCK_LEDGER) is None
    await beat(engine, STOCK_LEDGER, {"broker_fills": 3}, now=taken)
    b = await read_beat(engine, STOCK_LEDGER)
    assert b is not None and (b.beat_at, b.detail) == (taken, {"broker_fills": 3})


async def _benchmark(
    engine: AsyncEngine, now: datetime, *, quoted: datetime, closes: dict[date, float]
) -> dict[str, object]:
    from halal_trader.portfolio.snapshots import benchmark_moves

    async with engine.begin() as conn:
        await conn.execute(text("DELETE FROM quotes"))
        await conn.execute(text("DELETE FROM daily_bars"))
        await conn.execute(
            text(
                "INSERT INTO quotes (symbol, taken_at, price, prev_close) "
                "VALUES ('HLAL', :t, 66.89, 67.47)"
            ),
            {"t": quoted},
        )
        for day, close in closes.items():
            await conn.execute(
                text(
                    "INSERT INTO daily_bars (symbol, day, adjustment, open, high, low, close, "
                    "volume, fetched_at) VALUES ('HLAL', :d, 'raw', 1, 1, 1, :c, 1, now())"
                ),
                {"d": day, "c": close},
            )
    [got] = await benchmark_moves(engine, now)
    return got


async def test_a_benchmark_shows_the_whole_markets_close_once_it_is_stored(
    engine: AsyncEngine,
) -> None:
    """25 December 2026, a holiday: one exchange's -0.86% was shown as live HLAL, +0.47%."""
    now = datetime(2026, 12, 25, 21, 59, tzinfo=UTC)
    closes = {date(2026, 12, 23): 67.61, date(2026, 12, 24): 67.93}
    got = await _benchmark(engine, now, quoted=now, closes=closes)
    assert (got["price"], got["change_pct"]) == (67.93, 0.00473)
    assert (got["as_of"], got["live"], got["source"]) == ("2026-12-24", False, "close")


async def test_a_quote_is_live_only_in_an_open_session_and_while_fresh(
    engine: AsyncEngine,
) -> None:
    closes = {date(2026, 12, 22): 66.97, date(2026, 12, 23): 67.61}
    noon = datetime(2026, 12, 24, 17, 0, tzinfo=UTC)
    got = await _benchmark(engine, noon, quoted=noon, closes=closes)
    assert (got["price"], got["live"], got["source"]) == (66.89, True, "iex")
    assert got["change_pct"] == round(66.89 / 67.61 - 1, 5)  # from the whole market's close
    stale = await _benchmark(engine, noon, quoted=noon.replace(hour=15), closes=closes)
    assert stale["live"] is False
    # 13:30 on a half day: closed, and the day's close is not stored yet.
    shut = datetime(2026, 12, 24, 18, 30, tzinfo=UTC)
    after = await _benchmark(engine, shut, quoted=shut, closes=closes)
    assert (after["price"], after["live"], after["source"]) == (66.89, False, "iex")
    # Before the next open the quote still says the last session's price.
    early = datetime(2026, 12, 28, 13, 0, tzinfo=UTC)
    stored = closes | {date(2026, 12, 24): 67.93}
    assert (await _benchmark(engine, early, quoted=early, closes=stored))["price"] == 67.93
