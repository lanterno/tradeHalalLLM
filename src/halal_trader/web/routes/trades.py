"""GET /api/trades, and GET /api/day-trader/accounts: which accounts have any."""

from __future__ import annotations

from datetime import date, datetime

from fastapi import Depends, FastAPI
from fastapi.responses import JSONResponse
from sqlalchemy import text

from halal_trader.core.context import DashboardContext
from halal_trader.db.repos.trades import TradeRepoImpl
from halal_trader.market_hours import MARKET_TZ
from halal_trader.portfolio.core_account import (
    DAY_TRADER,
    DAY_TRADER_LIVE,
    DAY_TRADERS,
    day_trader_account,
)
from halal_trader.web._serializer import serialize
from halal_trader.web.dependencies import DayTraderAccount, get_ctx

LABELS = {DAY_TRADER: "Paper", DAY_TRADER_LIVE: "Real money"}


def register(app: FastAPI) -> None:
    @app.get("/api/trades")
    async def api_trades(
        limit: int = 100,
        offset: int = 0,
        symbol: str | None = None,
        side: str | None = None,
        status: str | None = None,
        from_date: date | None = None,
        to_date: date | None = None,
        account: DayTraderAccount = None,
        ctx: DashboardContext = Depends(get_ctx),
    ) -> JSONResponse:
        """Stock trades from the ``trades`` table, newest first.

        The filters run in the query, before the page is cut, so a page of
        one symbol is that symbol's trades and not the newest page's share
        of them. ``from_date``/``to_date`` are Eastern trading days, inclusive.
        """
        repo = TradeRepoImpl(ctx.engine, account) if account else ctx.repo
        trades = await repo.find_trades(
            limit=max(1, min(limit, 1000)),
            offset=max(0, offset),
            symbol=symbol,
            side=side,
            status=status,
            first_day=from_date,
            last_day=to_date,
        )
        return JSONResponse(serialize(trades))

    @app.get("/api/day-trader/accounts")
    async def api_day_trader_accounts(ctx: DashboardContext = Depends(get_ctx)) -> JSONResponse:
        """The day trader's accounts, the configured one first, with how many trades each
        has and the New York days of its first and last."""
        async with ctx.engine.connect() as conn:
            rows = await conn.execute(
                text(
                    "SELECT account, count(*) AS trades, min(timestamp) AS first, "
                    "max(timestamp) AS last FROM trades WHERE account = ANY(:a) GROUP BY account"
                ),
                {"a": list(DAY_TRADERS)},
            )
            had = {r.account: r for r in rows}
        current = day_trader_account(ctx.settings.alpaca.paper_trade)

        def day(at: datetime) -> str:
            return at.astimezone(MARKET_TZ).date().isoformat()

        return JSONResponse(
            [
                {
                    "account": name,
                    "label": LABELS[name],
                    "current": name == current,
                    "trades": had[name].trades if name in had else 0,
                    "first": day(had[name].first) if name in had else None,
                    "last": day(had[name].last) if name in had else None,
                }
                for name in sorted(DAY_TRADERS, key=lambda a: a != current)
            ]
        )
