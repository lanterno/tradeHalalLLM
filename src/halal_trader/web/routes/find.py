"""The phone's Find and Watch (find/).

GET  /api/market/names — every name on the newest screen, halal or not, with where it
     stands and why in plain words: what the phone's search reads.
GET  /api/market/closes — every name's newest close, its last year week by week, the
     splits since 2024 and around when each next reports: the whole screen in one answer.
GET  /api/market/find — every halal stock with the figures the lenses read, what
     each lens holds, joined and left since the session before, and the stars.
GET  /api/market/find/record — each lens's evenings and how they did.
POST /api/market/find/star {symbol, on} — star or unstar a stock; answers the stars.
POST /api/market/find/lens {id?, name, rules, sort, cloth} — save a lens of one's
     own, new (201) or changed; answers it as the table lists it.
POST /api/market/find/lens/{id}/remove — take one down.

All but the splits come from the database. An answer is kept until the stars or lenses change,
or five minutes. The writes are gated by the token like every other.
"""

from __future__ import annotations

import asyncio
import logging
import time
from typing import Any, Final

from fastapi import Depends, FastAPI, Request
from fastapi.responses import JSONResponse

from halal_trader.core.context import DashboardContext
from halal_trader.web.body import json_object
from halal_trader.web.dependencies import get_ctx

logger = logging.getLogger(__name__)

FRESH_S: Final = 300


def register(app: FastAPI) -> None:
    kept: dict[str, tuple[float, tuple[int, ...], dict[str, Any]]] = {}
    # a lock each: a record being worked out must not hold the table back
    locks = {
        "names": asyncio.Lock(),
        "closes": asyncio.Lock(),
        "table": asyncio.Lock(),
        "record": asyncio.Lock(),
    }

    def _shelf(ctx: DashboardContext) -> Any:
        from halal_trader.find.shelf import Shelf

        return Shelf(ctx.settings.resolve_data_dir())

    async def _kept(ctx: DashboardContext, key: str, make: Any) -> JSONResponse:
        from halal_trader.find.table import NoTable

        shelf = _shelf(ctx)
        async with locks[key]:
            hit, version = kept.get(key), shelf.version()
            if hit is not None and time.monotonic() - hit[0] < FRESH_S and hit[1] == version:
                return JSONResponse(hit[2])
            try:
                value = await make(shelf)
            except NoTable as exc:
                return JSONResponse({"unavailable": str(exc)})
            except Exception as exc:  # noqa: BLE001 -- the last good answer stands in
                logger.warning("find: %s not made: %r", key, exc)
                if hit is not None:
                    return JSONResponse(hit[2])
                return JSONResponse({"unavailable": "the screen could not be read"})
            kept[key] = (time.monotonic(), version, value)
            return JSONResponse(value)

    @app.get("/api/market/names")
    async def api_names(ctx: DashboardContext = Depends(get_ctx)) -> JSONResponse:
        from halal_trader.find import names
        from halal_trader.market_hours import today_eastern

        return await _kept(ctx, "names", lambda _: names.build(ctx.engine, today=today_eastern()))

    @app.get("/api/market/closes")
    async def api_closes(ctx: DashboardContext = Depends(get_ctx)) -> JSONResponse:
        from halal_trader.data.alpaca_market import AlpacaMarketData
        from halal_trader.find import closes
        from halal_trader.market_hours import today_eastern

        async def make(_: Any) -> dict[str, Any]:
            market = AlpacaMarketData.from_settings(ctx.settings)
            try:
                return await closes.build(ctx.engine, market, today=today_eastern())
            finally:
                await market.aclose()

        return await _kept(ctx, "closes", make)

    @app.get("/api/market/find")
    async def api_find(ctx: DashboardContext = Depends(get_ctx)) -> JSONResponse:
        from halal_trader.find import table
        from halal_trader.market_hours import today_eastern

        return await _kept(
            ctx, "table", lambda shelf: table.build(ctx.engine, shelf, today=today_eastern())
        )

    @app.get("/api/market/find/record")
    async def api_find_record(ctx: DashboardContext = Depends(get_ctx)) -> JSONResponse:
        from halal_trader.find import record
        from halal_trader.market_hours import today_eastern

        return await _kept(
            ctx, "record", lambda shelf: record.build(ctx.engine, shelf, today=today_eastern())
        )

    @app.post("/api/market/find/star")
    async def api_star(request: Request, ctx: DashboardContext = Depends(get_ctx)) -> JSONResponse:
        from halal_trader.find.lenses import LensError
        from halal_trader.portfolio.stock_page import valid_symbol

        raw = await json_object(request)
        if isinstance(raw, JSONResponse):
            return raw
        symbol, on = raw.get("symbol"), raw.get("on")
        if not isinstance(symbol, str) or not valid_symbol(symbol) or not isinstance(on, bool):
            return JSONResponse({"error": "a star is a symbol and on or off"}, status_code=422)
        try:
            return JSONResponse({"stars": _shelf(ctx).star(symbol, on)})
        except LensError as exc:
            return JSONResponse({"error": str(exc)}, status_code=429)

    @app.post("/api/market/find/lens")
    async def api_lens(request: Request, ctx: DashboardContext = Depends(get_ctx)) -> JSONResponse:
        from halal_trader.find.lenses import LensError
        from halal_trader.find.shelf import Full, NoLens

        raw = await json_object(request)
        if isinstance(raw, JSONResponse):
            return raw
        try:
            lens = _shelf(ctx).save(raw)
        except NoLens:
            return JSONResponse({"error": "no such lens"}, status_code=404)
        except Full as exc:
            return JSONResponse({"error": str(exc)}, status_code=429)
        except LensError as exc:
            return JSONResponse({"error": str(exc)}, status_code=422)
        return JSONResponse(
            {
                "id": lens.id,
                "name": lens.name,
                "ar": lens.ar,
                "rules": dict(lens.rules),
                "sort": lens.sort,
                "cloth": lens.cloth,
            },
            status_code=200 if raw.get("id") else 201,
        )

    @app.post("/api/market/find/lens/{lens_id}/remove")
    async def api_remove_lens(
        lens_id: str, request: Request, ctx: DashboardContext = Depends(get_ctx)
    ) -> JSONResponse:
        from halal_trader.find.shelf import NoLens

        raw = await json_object(request)
        if isinstance(raw, JSONResponse):
            return raw
        try:
            _shelf(ctx).remove(lens_id)
        except NoLens:
            return JSONResponse({"error": "no such lens"}, status_code=404)
        return JSONResponse({"removed": lens_id})
