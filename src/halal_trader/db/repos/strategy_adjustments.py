"""Strategy-adjustment repository: the self-review's observations.

Rows named after a setting (``max_position_pct``, ...) are history: until
2026-12-16 the review could move those in the prompt. Matching ``StrategyAdjustmentRepo``
Protocol in ``protocols.py``.
"""

from __future__ import annotations

from typing import Any

from sqlalchemy.ext.asyncio import AsyncEngine
from sqlmodel import col, select
from sqlmodel.ext.asyncio.session import AsyncSession

from halal_trader.db.models import StrategyAdjustment


class StrategyAdjustmentRepoImpl:
    """Concrete implementation of :class:`StrategyAdjustmentRepo`."""

    def __init__(self, engine: AsyncEngine) -> None:
        self._engine = engine

    async def record_strategy_adjustment(
        self,
        parameter: str,
        old_value: float | None,
        new_value: float,
        reasoning: str | None = None,
    ) -> int:
        adj = StrategyAdjustment(
            parameter=parameter,
            old_value=old_value,
            new_value=new_value,
            reasoning=reasoning,
        )
        async with AsyncSession(self._engine) as session:
            session.add(adj)
            await session.commit()
            await session.refresh(adj)
            assert adj.id is not None
            return adj.id

    async def get_recent_adjustments(self, limit: int = 20) -> list[dict[str, Any]]:
        async with AsyncSession(self._engine) as session:
            statement = (
                select(StrategyAdjustment)
                .order_by(col(StrategyAdjustment.timestamp).desc())
                .limit(limit)
            )
            results = await session.exec(statement)
            return [r.model_dump() for r in results.all()]
