"""The drawdown breaker trips, stays tripped, and belongs to one account (HAL-12)."""

from __future__ import annotations

from datetime import timedelta

from sqlmodel.ext.asyncio.session import AsyncSession

from halal_trader.core import drawdown
from halal_trader.db.models import DailyPnl
from halal_trader.market_hours import today_eastern


async def _days(engine, account: str, *equities: float) -> None:
    """``equities`` as the account's end-of-day equity, the last one yesterday."""
    async with AsyncSession(engine) as session:
        for ago, equity in enumerate(reversed(equities), start=1):
            day = (today_eastern() - timedelta(days=ago)).isoformat()
            session.add(
                DailyPnl(account=account, date=day, starting_equity=equity, ending_equity=equity)
            )
        await session.commit()


async def _check(engine, equity: float, account: str = "live"):
    return await drawdown.check(engine, account, equity=equity, max_drawdown_pct=0.08)


async def test_it_trips_below_the_stored_peak_and_alerts_once(engine):
    await _days(engine, "live", 9.0, 10.0, 9.6)
    state, now = await _check(engine, 9.3)
    assert not state.tripped and not now and state.peak == 10.0

    state, now = await _check(engine, 9.1)
    assert state.tripped and now and "9.0%" in (state.reason or "")

    # A new process, and a recovery: still off until the operator says so.
    state, now = await _check(engine, 9.9)
    assert state.tripped and not now


async def test_a_resume_restarts_the_peak(engine):
    await _days(engine, "live", 10.0)
    await _check(engine, 9.0)
    assert await drawdown.resume(engine, "live", resumed_by="test")
    assert not await drawdown.resume(engine, "live")
    state, _ = await _check(engine, 9.0)
    assert not state.tripped and state.peak == 9.0
    assert not (await drawdown.get_trip(engine, "live"))["tripped"]


async def test_one_account_does_not_trip_the_other(engine):
    await _days(engine, "paper", 100_000.0)
    state, _ = await _check(engine, 10.0, "live")
    assert not state.tripped
    state, _ = await _check(engine, 90_000.0, "paper")
    assert state.tripped
    assert not (await drawdown.get_trip(engine, "live"))["tripped"]


async def test_a_peak_older_than_twenty_days_is_forgotten(engine):
    await _days(engine, "live", 20.0, *[10.0] * 20)
    state, _ = await _check(engine, 9.9)
    assert state.peak == 10.0


async def test_a_tripped_cycle_decides_nothing_and_alerts_once(engine):
    """The cycle stops before the model is asked, and tells the reactor."""
    from types import SimpleNamespace
    from unittest.mock import AsyncMock, MagicMock

    from halal_trader.trading.cycle import TradingCycleService

    await _days(engine, "paper", 100_000.0)
    account = SimpleNamespace(effective_equity=91_000.0, cash=91_000.0)
    broker = MagicMock(get_account_info=AsyncMock(return_value=account))
    strategy, alerts = MagicMock(analyze=AsyncMock()), MagicMock(notify=AsyncMock())
    cycle = TradingCycleService(
        broker, MagicMock(), strategy, MagicMock(), MagicMock(), alerts=alerts, engine=engine
    )
    for _ in range(2):
        await cycle._run_cycle_impl()
    strategy.analyze.assert_not_awaited()
    alerts.notify.assert_awaited_once()
    assert "9.0%" in (cycle.last_risk_halt or "")
