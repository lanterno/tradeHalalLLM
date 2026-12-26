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

All but the splits come from the database. The answers are kept and made again in the
background (web/ready.py); one that rests on the stars or lenses is made on the spot when
they change. ``late`` on Find says when its prices or its screen are older than they should
be (portfolio/late.py). The writes are gated by the token like every other.
"""

from __future__ import annotations

from datetime import datetime
from typing import Any

from fastapi import Depends, FastAPI, Request
from fastapi.responses import JSONResponse

from halal_trader.core.context import DashboardContext
from halal_trader.web.body import json_object
from halal_trader.web.dependencies import get_ctx
from halal_trader.web.ready import Kept


def _shelf(ctx: DashboardContext) -> Any:
    from halal_trader.find.shelf import Shelf

    return Shelf(ctx.settings.resolve_data_dir())


async def _make_names(ctx: DashboardContext) -> dict[str, Any]:
    from halal_trader.find import names
    from halal_trader.market_hours import today_eastern

    return await names.build(ctx.engine, today=today_eastern())


async def _make_closes(ctx: DashboardContext) -> dict[str, Any]:
    from halal_trader.data.alpaca_market import AlpacaMarketData
    from halal_trader.find import closes
    from halal_trader.market_hours import today_eastern

    market = AlpacaMarketData.from_settings(ctx.settings)
    try:
        return await closes.build(ctx.engine, market, today=today_eastern())
    finally:
        await market.aclose()


async def _make_table(ctx: DashboardContext) -> dict[str, Any]:
    from halal_trader.find import table
    from halal_trader.market_hours import today_eastern

    return await table.build(ctx.engine, _shelf(ctx), today=today_eastern())


async def _make_record(ctx: DashboardContext) -> dict[str, Any]:
    from halal_trader.find import record
    from halal_trader.market_hours import today_eastern

    return await record.build(ctx.engine, _shelf(ctx), today=today_eastern())


def _late(found: dict[str, Any], now: datetime) -> str | None:
    from halal_trader.portfolio import late

    if "unavailable" in found:
        return None
    return late.prices(found["session"], late.owed_close(now)) or late.screen(found["screen"], now)


def register(app: FastAPI) -> None:
    def shelf_version(ctx: DashboardContext) -> object:
        return _shelf(ctx).version()

    unread = "the screen could not be read"
    names = Kept("names", _make_names, unread=unread)
    table = Kept("find", _make_table, unread=unread, version=shelf_version)
    record = Kept("find record", _make_record, unread=unread, version=shelf_version)
    # Without the splits a holding is counted wrongly, so that answer is not kept for long.
    closes = Kept(
        "closes", _make_closes, unread=unread, whole=lambda a: a.get("splits") is not None
    )
    app.state.ready[:0] = (names, table, record, closes)  # before the board

    @app.get("/api/market/names")
    async def api_names(ctx: DashboardContext = Depends(get_ctx)) -> JSONResponse:
        return JSONResponse(await names.get(ctx))

    @app.get("/api/market/closes")
    async def api_closes(ctx: DashboardContext = Depends(get_ctx)) -> JSONResponse:
        return JSONResponse(await closes.get(ctx))

    @app.get("/api/market/find")
    async def api_find(ctx: DashboardContext = Depends(get_ctx)) -> JSONResponse:
        from halal_trader.market_hours import now_eastern

        found = await table.get(ctx)
        return JSONResponse({**found, "late": _late(found, now_eastern())})

    @app.get("/api/market/find/record")
    async def api_find_record(ctx: DashboardContext = Depends(get_ctx)) -> JSONResponse:
        return JSONResponse(await record.get(ctx))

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
