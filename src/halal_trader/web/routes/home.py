"""GET /api/home — the dashboard's home page: money, the core portfolio, the
market and what the automation does next (assembled in portfolio/home.py).

GET /api/market/board — the halal stocks that moved and traded most in the
latest session (portfolio/market_board.py). It reads Alpaca, not the database,
so one answer is kept for a few minutes and every open tab shares it; its
`market` (open or closed, and until when) is read at each request."""

from __future__ import annotations

import asyncio
import logging
import time
from typing import Any

from fastapi import Depends, FastAPI
from fastapi.responses import JSONResponse

from halal_trader.core.context import DashboardContext
from halal_trader.web.dependencies import get_ctx

logger = logging.getLogger(__name__)

# Bars are 16 minutes late anyway; once the session is complete they stop changing.
FRESH_OPEN_S = 300
FRESH_CLOSED_S = 1800


class _Board:
    def __init__(self) -> None:
        self.lock = asyncio.Lock()
        self.value: dict[str, Any] | None = None
        self.at = 0.0

    def fresh(self) -> bool:
        if self.value is None:
            return False
        ttl = FRESH_CLOSED_S if self.value.get("complete") else FRESH_OPEN_S
        return time.monotonic() - self.at < ttl


def register(app: FastAPI) -> None:
    board = _Board()

    @app.get("/api/home")
    async def api_home(ctx: DashboardContext = Depends(get_ctx)) -> JSONResponse:
        from halal_trader.portfolio.home import build

        return JSONResponse(await build(ctx.engine, ctx.settings))

    @app.get("/api/market/board")
    async def api_market_board(ctx: DashboardContext = Depends(get_ctx)) -> JSONResponse:
        from halal_trader.market_hours import now_eastern
        from halal_trader.portfolio import market_board

        async with board.lock:
            if not board.fresh():
                try:
                    board.value = await market_board.build(ctx.engine, ctx.settings)
                    board.at = time.monotonic()
                except Exception as exc:  # noqa: BLE001 -- a failed read keeps the last board
                    logger.warning("market board not refreshed: %r", exc)
            current = board.value or {"unavailable": "Alpaca's bars could not be read"}
            # The clock is read now, not with the cached board.
            return JSONResponse({**current, "market": market_board.clock(now_eastern())})
