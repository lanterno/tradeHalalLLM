"""Reading a phone's or a page's JSON body, the same way for every write."""

from __future__ import annotations

from typing import Any, Final

from fastapi import Request
from fastapi.responses import JSONResponse

MOST_BODY: Final = 4096


async def json_object(request: Request) -> dict[str, Any] | JSONResponse:
    """The body as an object, or the refusal to answer with.

    Beside the token (middleware/auth.py): JSON only, never from another site, short."""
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
        return JSONResponse({"error": "the body is not an object"}, status_code=400)
    return raw
