"""GET /api/home — the dashboard's home page: money, the core portfolio, the
market and what the automation does next (assembled in portfolio/home.py).

GET /api/market/board — the halal stocks that moved and traded most in the
latest session (portfolio/market_board.py). It reads Alpaca, not the database,
so one answer is kept (five minutes in session, else made again in the background:
web/ready.py) and every open tab shares it; its `market` (open or closed, and until
when) and `late` (portfolio/late.py) are read at each request.

GET /api/market/history/{symbol}?range=1D|1W|1M|3M|1Y|5Y and
GET /api/market/stock/{symbol} — one stock's chart and page, opened from the
board (portfolio/stock_page.py). Each answer is kept a few minutes per symbol
and range, and the last good one stands in while Alpaca fails. Opening a page
starts its deep dive when one is due (portfolio/stock_reading.py); the page
says whether it is being written."""

from __future__ import annotations

import asyncio
import logging
import time
from collections import OrderedDict
from collections.abc import Awaitable, Callable
from typing import Any

from fastapi import Depends, FastAPI, Query
from fastapi.responses import JSONResponse

from halal_trader.core.context import DashboardContext
from halal_trader.web.dependencies import get_ctx
from halal_trader.web.ready import LASTS_S, Kept

logger = logging.getLogger(__name__)

# Bars are 16 minutes late anyway; once the session is complete they stop changing.
FRESH_OPEN_S = 300
FRESH_CLOSED_S = 1800


async def _make_board(ctx: DashboardContext) -> dict[str, Any]:
    from halal_trader.portfolio import market_board

    return await market_board.build(ctx.engine, ctx.settings)


def _board_lasts(board: dict[str, Any]) -> float:
    """A whole session's board holds until the next one opens."""
    from halal_trader.market_hours import is_market_open_local

    return LASTS_S if board.get("complete") and not is_market_open_local() else FRESH_OPEN_S


class _Pages:
    """Answers kept per key: fresh for ``ttl`` seconds, the last good one after."""

    def __init__(self, most: int = 256) -> None:
        self.most = most
        self.values: OrderedDict[str, tuple[float, dict[str, Any] | None]] = OrderedDict()
        self.locks: dict[str, asyncio.Lock] = {}

    async def get(
        self, key: str, ttl: float, make: Callable[[], Awaitable[dict[str, Any] | None]]
    ) -> tuple[dict[str, Any] | None, bool]:
        """(answer, read): ``read`` is False when nothing could be read and none is kept."""
        lock = self.locks.setdefault(key, asyncio.Lock())
        async with lock:
            kept = self.values.get(key)
            if kept is not None and time.monotonic() - kept[0] < ttl:
                return kept[1], True
            try:
                value = await make()
            except Exception as exc:  # noqa: BLE001 -- a failed read keeps the last answer
                logger.warning("market page %s not refreshed: %r", key, exc)
                return (kept[1], True) if kept is not None else (None, False)
            self.values[key] = (time.monotonic(), value)
            self.values.move_to_end(key)
            while len(self.values) > self.most:
                old, _ = self.values.popitem(last=False)
                self.locks.pop(old, None)
            return value, True


def register(app: FastAPI) -> None:
    board = Kept(
        "market board",
        _make_board,
        unread="Alpaca's bars could not be read",
        lasts=_board_lasts,
    )
    app.state.ready.append(board)
    pages = _Pages()
    readings: dict[str, Any] = {}  # the deep dives' writer, made at the first page

    @app.get("/api/home")
    async def api_home(ctx: DashboardContext = Depends(get_ctx)) -> JSONResponse:
        from halal_trader.portfolio.home import build

        return JSONResponse(await build(ctx.engine, ctx.settings))

    @app.get("/api/market/board")
    async def api_market_board(ctx: DashboardContext = Depends(get_ctx)) -> JSONResponse:
        from halal_trader.market_hours import now_eastern
        from halal_trader.portfolio import late, market_board

        current, now = await board.get(ctx), now_eastern()
        said = None
        if "unavailable" not in current:
            said = late.prices(current["session"], late.closed_session(now)) or late.screen(
                current["screen"], now
            )
        # The clock is read now, not with the kept board.
        return JSONResponse({**current, "market": market_board.clock(now), "late": said})

    def _ttl(now: Any) -> float:
        from halal_trader.portfolio import market_board

        return FRESH_OPEN_S if market_board.clock(now)["open"] else FRESH_CLOSED_S

    @app.get("/api/market/history/{symbol}")
    async def api_market_history(
        symbol: str,
        span: str = Query("1D", alias="range"),
        ctx: DashboardContext = Depends(get_ctx),
    ) -> JSONResponse:
        from halal_trader.data.alpaca_market import AlpacaMarketData
        from halal_trader.market_hours import now_eastern
        from halal_trader.portfolio import stock_page

        symbol = symbol.upper()
        if not stock_page.valid_symbol(symbol) or span not in stock_page.RANGES:
            return JSONResponse({"error": "unknown symbol or range"}, status_code=404)
        now = now_eastern()

        async def make() -> dict[str, Any]:
            market = AlpacaMarketData.from_settings(ctx.settings)
            try:
                return await stock_page.history(market, symbol, span, now=now)
            finally:
                await market.aclose()

        value, read = await pages.get(f"history:{symbol}:{span}", _ttl(now), make)
        if not read:
            return JSONResponse({"unavailable": "Alpaca's bars could not be read"})
        return JSONResponse(value)

    @app.get("/api/market/stock/{symbol}")
    async def api_market_stock(
        symbol: str, ctx: DashboardContext = Depends(get_ctx)
    ) -> JSONResponse:
        from halal_trader.compliance.sec import SecClient
        from halal_trader.data.alpaca_market import AlpacaMarketData
        from halal_trader.market_hours import now_eastern
        from halal_trader.portfolio import late, stock_page

        symbol = symbol.upper()
        if not stock_page.valid_symbol(symbol):
            return JSONResponse({"error": "unknown symbol"}, status_code=404)
        now = now_eastern()

        async def make() -> dict[str, Any] | None:
            market = AlpacaMarketData.from_settings(ctx.settings)
            agent = ctx.settings.edgar.user_agent
            sec = SecClient(agent) if "@" in agent else None
            try:
                return await stock_page.page(ctx.engine, market, symbol, sec=sec, now=now)
            finally:
                await market.aclose()
                if sec is not None:
                    await sec.aclose()

        value, read = await pages.get(f"stock:{symbol}", _ttl(now), make)
        if not read:
            return JSONResponse({"unavailable": "Alpaca's bars could not be read", "late": None})
        if value is None:
            return JSONResponse({"error": f"{symbol} is not in the halal screen"}, status_code=404)
        # A stock that did not trade is not late: the market fund read beside it says whether
        # a newer session has come.
        page = {k: v for k, v in value.items() if k != "market_session"}
        shown = max((page["quote"] or {}).get("session") or "", value.get("market_session") or "")
        said = late.prices(shown or None, late.closed_session(now)) or late.screen(
            page["halal"]["screen"], now
        )
        # The reading is looked up at every request, not kept with the page.
        return JSONResponse({**await _writer(ctx).attach(page, now=now), "late": said})

    def _writer(ctx: DashboardContext) -> Any:
        from halal_trader.portfolio import stock_reading

        if "writer" not in readings:
            sessions = stock_reading.web_sessions(ctx.engine, ctx.settings)
            readings["writer"] = stock_reading.Writer(ctx.engine, sessions)
        return readings["writer"]
