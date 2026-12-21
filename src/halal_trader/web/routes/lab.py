"""The phone's Opening and Lab (lab/).

GET  /api/market/opening — today's halal stocks as the morning goes (16 minutes
     late), or the last stored session, and each rule's picks on it.
GET  /api/market/lab — every rule: its test over five and three years, its paper.
GET  /api/market/lab/{id} — one rule's page: its $1,000, its recent picks.
POST /api/market/lab — write a rule down (fixed choices only; lab/rules.py),
     then test it in the background. Gated by the token like every write: the
     phone reaches it through souq's fixed reader, which sends the token itself.
     At most RULES_A_DAY a day, MAX_RULES in all.
"""

from __future__ import annotations

import asyncio
import logging
import time
from datetime import UTC, datetime
from typing import Any, Final

from fastapi import Depends, FastAPI, Request
from fastapi.responses import JSONResponse

from halal_trader.core.context import DashboardContext
from halal_trader.web.dependencies import get_ctx

logger = logging.getLogger(__name__)

OPENING_FRESH_S: Final = 60
RULES_A_DAY: Final = 20
MOST_BODY: Final = 4096


def register(app: FastAPI) -> None:
    kept: dict[str, tuple[float, dict[str, Any]]] = {}
    lock = asyncio.Lock()
    writing = asyncio.Lock()  # one rule written down at a time: ids are taken in turn
    testing: set[asyncio.Task[Any]] = set()

    @app.get("/api/market/opening")
    async def api_opening(ctx: DashboardContext = Depends(get_ctx)) -> JSONResponse:
        from halal_trader.lab import opening
        from halal_trader.market_hours import now_eastern

        async with lock:
            hit = kept.get("opening")
            if hit is not None and time.monotonic() - hit[0] < OPENING_FRESH_S:
                return JSONResponse(hit[1])
            try:
                value = await opening.build(
                    ctx.engine, ctx.settings, ctx.settings.resolve_data_dir(), now=now_eastern()
                )
            except Exception as exc:  # noqa: BLE001 -- the last good answer stands in
                logger.warning("opening not read: %r", exc)
                if hit is not None:
                    return JSONResponse({**hit[1], "stale": True})
                return JSONResponse({"unavailable": "the morning's bars could not be read"})
            kept["opening"] = (time.monotonic(), value)
            return JSONResponse(value)

    @app.get("/api/market/lab")
    async def api_lab(ctx: DashboardContext = Depends(get_ctx)) -> JSONResponse:
        from halal_trader.lab import book, opening, rules

        data_dir = ctx.settings.resolve_data_dir()

        def read() -> dict[str, Any]:
            last = opening.last_session(data_dir)
            return {
                # newest first; rules written down together in the order of their ids
                "rules": [
                    book.card(data_dir, r)
                    for r in sorted(
                        rules.all_rules(data_dir),
                        key=lambda r: (-datetime.fromisoformat(r.registered_at).timestamp(), r.id),
                    )
                ],
                "stored_through": last.isoformat() if last else None,
                "choices": _choices(),
            }

        return JSONResponse(await asyncio.to_thread(read))

    @app.get("/api/market/lab/{rule_id}")
    async def api_rule(rule_id: str, ctx: DashboardContext = Depends(get_ctx)) -> JSONResponse:
        from halal_trader.lab import book, rules

        data_dir = ctx.settings.resolve_data_dir()
        rule = rules.load(data_dir, rule_id)
        if rule is None:
            return JSONResponse({"error": "no such rule"}, status_code=404)
        return JSONResponse(await asyncio.to_thread(book.page, data_dir, rule))

    @app.post("/api/market/lab")
    async def api_new_rule(
        request: Request, ctx: DashboardContext = Depends(get_ctx)
    ) -> JSONResponse:
        from halal_trader.lab import book, rules

        data_dir = ctx.settings.resolve_data_dir()
        # Beside the token: JSON only, never from another site, and short.
        if request.headers.get("sec-fetch-site", "") == "cross-site":
            return JSONResponse({"error": "not from another site"}, status_code=403)
        if not request.headers.get("content-type", "").startswith("application/json"):
            return JSONResponse({"error": "the body is not JSON"}, status_code=415)
        if int(request.headers.get("content-length") or 0) > MOST_BODY:
            return JSONResponse({"error": "the body is too long"}, status_code=413)
        try:
            raw = await request.json()
        except ValueError:
            return JSONResponse({"error": "the body is not JSON"}, status_code=400)
        if not isinstance(raw, dict):
            return JSONResponse({"error": "the body is not a rule"}, status_code=400)
        today = datetime.now(UTC).date().isoformat()
        async with writing:
            if len(rules.all_rules(data_dir)) >= rules.MAX_RULES:
                return JSONResponse(
                    {"error": f"the lab holds at most {rules.MAX_RULES} rules"}, status_code=429
                )
            if sum(r.registered_at[:10] == today for r in rules.all_rules(data_dir)) >= RULES_A_DAY:
                return JSONResponse(
                    {"error": f"at most {RULES_A_DAY} new rules a day"}, status_code=429
                )
            try:
                rule = rules.save(data_dir, rules.check(raw))
            except rules.RuleError as exc:
                return JSONResponse({"error": str(exc)}, status_code=422)

        async def run() -> None:
            try:
                await asyncio.get_running_loop().run_in_executor(
                    book.TESTS, book.test, data_dir, rule
                )
            except Exception as exc:  # noqa: BLE001 -- the card shows it untested
                logger.warning("lab: %s not tested: %r", rule.id, exc)

        task = asyncio.create_task(run(), name=f"lab-test-{rule.id}")
        testing.add(task)
        task.add_done_callback(testing.discard)
        return JSONResponse(book.card(data_dir, rule), status_code=201)


def _choices() -> dict[str, Any]:
    """What a phone may choose from, so it never offers what the server refuses."""
    from halal_trader.lab import rules

    return {
        "rank_by": list(rules.RANK_BY),
        "buy_at": list(rules.BUY_AT),
        "sell_at": list(rules.SELL_AT),
        "top": list(rules.TOPS),
        "stop": list(rules.STOPS),
        "min_grade": list(rules.GRADES),
        "filters": list(rules.FILTERS),
    }
