"""The day-trader on a small real-money account: its own books, fractions of a
share, and an account that cannot borrow."""

from __future__ import annotations

from datetime import date, datetime
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncEngine

from halal_trader import market_hours
from halal_trader.config import AlpacaSettings, Settings
from halal_trader.core import safeguards
from halal_trader.db.repos.stock_pnl import StockPnlRepoImpl
from halal_trader.db.repos.trades import TradeRepoImpl
from halal_trader.domain.models import Account, TradeAction, TradeDecision
from halal_trader.execution.ledger import reconcile_fills
from halal_trader.portfolio.core_account import broker_accounts
from halal_trader.trading.executor import MIN_FRACTIONAL_BUY_USD, TradeExecutor
from halal_trader.trading.portfolio import PortfolioTracker
from halal_trader.trading.strategy import TradingStrategy

# ── books ──────────────────────────────────────────────────────


async def test_live_and_paper_trades_never_mix(engine: AsyncEngine) -> None:
    paper, live = TradeRepoImpl(engine, "paper"), TradeRepoImpl(engine, "live")
    await paper.record_trade("AAPL", "buy", 70, price=300.0, status="filled")
    await live.record_trade("MSFT", "buy", 0.004, price=500.0, status="filled")

    assert [t.symbol for t in await paper.get_open_trades()] == ["AAPL"]
    assert [t.symbol for t in await live.get_open_trades()] == ["MSFT"]
    # A live close of a name the paper book also holds leaves paper's alone.
    assert await live.close_open_trades_for_symbol("AAPL", 301.0, "x") == 0
    assert [t["symbol"] for t in await live.get_recent_trades()] == ["MSFT"]


async def test_the_first_live_day_is_not_a_loss_against_the_paper_balance(
    engine: AsyncEngine,
) -> None:
    await StockPnlRepoImpl(engine, "paper").start_day(103_249.97)  # that morning, on paper
    broker = MagicMock()
    broker.get_account_info = AsyncMock(return_value=Account(equity=10.0, portfolio_value=10.0))
    tracker = PortfolioTracker(
        broker,
        TradeRepoImpl(engine, "live"),
        daily_loss_limit=0.02,
        pnl_repo=StockPnlRepoImpl(engine, "live"),
    )

    assert await tracker.should_halt_trading() is False
    assert await tracker.get_current_pnl() == 0.0
    # The limit still works at this size: 2% of $10 is 20 cents.
    broker.get_account_info.return_value = Account(equity=9.79, portfolio_value=9.79)
    assert await tracker.should_halt_trading() is True


async def test_fills_are_reconciled_on_one_account(engine: AsyncEngine) -> None:
    day = date(2026, 12, 16)
    async with engine.begin() as conn:
        for account, qty in (("paper", 5.0), ("live", 0.01)):
            await conn.execute(
                text(
                    "INSERT INTO broker_activities (id, activity_type, transaction_time, symbol, "
                    "side, qty, raw, account) VALUES (:a, 'FILL', '2026-12-16T16:00Z', 'AAPL', "
                    "'buy', :q, '{}', :a)"
                ),
                {"a": account, "q": qty},
            )
    live = await reconcile_fills(engine, day, account="live")
    assert (live.broker_fills, live.drifts[0].broker_qty) == (1, 0.01)


def test_the_live_account_has_its_own_name() -> None:
    settings = SimpleNamespace(
        alpaca=SimpleNamespace(api_key="k", secret_key="s", paper_trade=False),
        core=SimpleNamespace(enabled=False),
        agent=SimpleNamespace(enabled=False),
    )
    (account,) = broker_accounts(settings)
    assert (account.name, account.paper) == ("live", False)


# ── fractions of a share ───────────────────────────────────────


def _executor(*, fractional: bool, equity: float, price: float) -> tuple[TradeExecutor, MagicMock]:
    broker = MagicMock()
    broker.get_account_info = AsyncMock(
        return_value=Account(
            equity=equity, buying_power=equity, cash=equity, portfolio_value=equity
        )
    )
    broker.get_stock_snapshot = AsyncMock(return_value={"AAPL": {"latestTrade": {"p": price}}})
    broker.place_order = AsyncMock(return_value={"id": "o1"})
    broker.get_order_by_id = AsyncMock(
        return_value={"status": "filled", "filled_qty": "0.006", "filled_avg_price": str(price)}
    )
    repo = MagicMock()
    repo.record_trade = AsyncMock(return_value=1)
    repo.settle_trade = AsyncMock()
    repo.get_recently_closed = AsyncMock(return_value=[])
    repo.get_recent_sells = AsyncMock(return_value=[])
    return (
        TradeExecutor(
            broker,
            repo,
            max_position_pct=0.20,
            max_simultaneous_positions=5,
            max_sector_pct=0,
            fractional=fractional,
        ),
        broker,
    )


def _buy(quantity: float) -> TradeDecision:
    return TradeDecision(
        action=TradeAction.BUY, symbol="AAPL", quantity=quantity, confidence=0.9, reasoning="r"
    )


@pytest.fixture
def _mid_session(monkeypatch: pytest.MonkeyPatch) -> None:
    pinned = datetime(2026, 9, 30, 10, 30, tzinfo=market_hours.MARKET_TZ)
    monkeypatch.setattr(market_hours, "now_eastern", lambda: pinned)


@pytest.mark.usefixtures("_mid_session")
@pytest.mark.parametrize(
    ("fractional", "equity", "quantity", "status", "sent"),
    [
        (True, 10.0, 0.0066666666, "filled", 0.006666),  # $2.00 of a $300 share, rounded down
        (True, 10.0, 0.003, "rejected", None),  # $0.90: under Alpaca's $1 minimum
        (True, 10.0, 0.01, "rejected", None),  # $3.00: over the 20% cap
        (False, 103_000.0, 10.7, "filled", 10.0),  # whole shares, as on paper
        (False, 103_000.0, 0.5, "rejected", None),
    ],
)
async def test_buy_sizes(
    fractional: bool, equity: float, quantity: float, status: str, sent: float | None
) -> None:
    executor, broker = _executor(fractional=fractional, equity=equity, price=300.0)
    result = await executor._execute_buy(_buy(quantity), positions=[])
    assert result["status"] == status, result
    if sent is None:
        broker.place_order.assert_not_awaited()
    else:
        assert broker.place_order.await_args.kwargs["quantity"] == sent


@pytest.mark.parametrize("fractional", [True, False])
async def test_the_prompt_asks_for_what_the_account_can_buy(fractional: bool) -> None:
    strategy = TradingStrategy(
        MagicMock(),
        MagicMock(),
        llm_provider_name="t",
        max_position_pct=0.2,
        daily_loss_limit=0.02,
        max_simultaneous_positions=5,
        fractional=fractional,
    )
    strategy._run_llm_analysis = AsyncMock()  # type: ignore[method-assign]
    await strategy.analyze(Account(equity=10.0, portfolio_value=10.0), [], ["AAPL"], {}, {})
    system = strategy._run_llm_analysis.await_args.args[0]
    assert ("FRACTIONS of a share" in system) is fractional
    # The bot is asked for what the executor accepts (they once disagreed).
    assert (f"at least ${MIN_FRACTIONAL_BUY_USD:.2f}" in system) is fractional
    assert ("in shares (whole shares only)" in system) is not fractional


# ── an account that cannot borrow ──────────────────────────────


def _live_settings(paper: bool = False) -> Settings:
    return Settings(
        _env_file=None,
        alpaca=AlpacaSettings(_env_file=None, api_key="k", secret_key="s", paper_trade=paper),
    )


@pytest.mark.parametrize(
    ("account", "refusal"),
    [
        (Account(cash=10, multiplier=1, shorting_enabled=False), None),
        (Account(cash=10, multiplier=2, shorting_enabled=False), "margin account"),
        (Account(cash=10, multiplier=1, shorting_enabled=True), "shorting"),
        (Account(cash=-1, multiplier=1, shorting_enabled=False), "owes"),
        (Account(cash=10), "unknown"),
        (None, "no API keys"),
    ],
)
async def test_a_live_account_that_could_borrow_is_refused(
    monkeypatch: pytest.MonkeyPatch, account: Account | None, refusal: str | None
) -> None:
    monkeypatch.setattr(safeguards, "day_trader_account", AsyncMock(return_value=account))
    if refusal is None:
        assert await safeguards.check_live_account(_live_settings()) is True
    else:
        with pytest.raises(safeguards.LiveModeError, match=refusal):
            await safeguards.check_live_account(_live_settings())


async def test_paper_reads_no_account(monkeypatch: pytest.MonkeyPatch) -> None:
    read = AsyncMock()
    monkeypatch.setattr(safeguards, "day_trader_account", read)
    assert await safeguards.check_live_account(_live_settings(paper=True)) is False
    read.assert_not_awaited()


@pytest.mark.parametrize(
    ("balance", "cash", "safe"), [(10.0, 10.0, True), (26.0, 26.0, False), (10.0, -0.5, False)]
)
async def test_the_live_cycle_stops_on_a_debit_or_more_money_than_agreed(
    balance: float, cash: float, safe: bool
) -> None:
    checker = safeguards.LiveModeChecker(settings=_live_settings(), market="stocks")
    assert await checker.assert_safe(account_balance=balance, cash=cash) is safe
