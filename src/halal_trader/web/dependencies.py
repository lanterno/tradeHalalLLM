"""FastAPI dependency-injection seam for the typed dashboard context.

Every route takes a :class:`DashboardContext` via ``Depends(get_ctx)``;
the context is attached to the FastAPI app at startup (lifespan) and
pulled out on each request via ``request.app.state.ctx``.
"""

from __future__ import annotations

from typing import Annotated

from fastapi import Query, Request

from halal_trader.core.context import DashboardContext
from halal_trader.portfolio.core_account import DAY_TRADERS

# One of the day trader's accounts; absent, the configured one. Anything else is a 422.
DayTraderAccount = Annotated[str | None, Query(pattern=f"^({'|'.join(DAY_TRADERS)})$")]


def get_ctx(request: Request) -> DashboardContext:
    """Resolve the request-scoped dashboard context.

    Raises ``RuntimeError`` if the lifespan didn't install a context
    on the app — a programming error we want to surface loudly rather
    than silently 500.
    """
    ctx: DashboardContext | None = getattr(request.app.state, "ctx", None)
    if ctx is None:
        raise RuntimeError("DashboardContext not attached to FastAPI app — did the lifespan run?")
    return ctx
