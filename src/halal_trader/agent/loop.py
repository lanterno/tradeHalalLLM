"""One sitting: the model asks for tools, code runs them, until it is finished.

Bounded three ways: turns, dollars, and the monthly pool behind every call.
Running out leaves the book as it is, with its stops in place. Each step is
stored as it happens (``agent_steps``), so a session that dies can be read.
"""

from __future__ import annotations

import logging
import time
from collections.abc import Sequence
from datetime import UTC, datetime
from typing import Any, Final

from sqlalchemy.ext.asyncio import AsyncEngine, AsyncSession

from halal_trader.agent.prompts import NEARLY_SPENT, NOT_FINISHED
from halal_trader.agent.toolbox import AgentTool, ToolError, clip
from halal_trader.core.llm.claude import ClaudeLLM
from halal_trader.db.models import AgentSession, AgentStep
from halal_trader.market_hours import today_eastern

logger = logging.getLogger(__name__)

WARN_AT: Final = 0.7  # of the money, when the model is told to conclude
LAST_TURNS: Final = 3
FINISH: Final = "finish"


async def open_session(
    engine: AsyncEngine,
    *,
    book: str,
    kind: str,
    trigger: str,
    model: str,
    prompt_version: str,
) -> AgentSession:
    row = AgentSession(
        book=book,
        kind=kind,
        trigger=trigger,
        day=today_eastern(),
        started_at=datetime.now(UTC),
        model=model,
        prompt_version=prompt_version,
    )
    await _save(engine, row)
    return row


async def run(
    engine: AsyncEngine,
    llm: ClaudeLLM,
    row: AgentSession,
    *,
    system: str,
    briefing: str,
    tools: Sequence[AgentTool],
    max_turns: int,
    usd_cap: float,
) -> AgentSession:
    """Run ``row``'s session to its end. Never raises: a failure is its status."""
    try:
        await _converse(engine, llm, row, system, briefing, tools, max_turns, usd_cap)
    except Exception as exc:  # noqa: BLE001 -- recorded; the stops stay
        return await fail(engine, row, exc)
    row.finished_at = datetime.now(UTC)
    await _save(engine, row)
    return row


async def fail(engine: AsyncEngine, row: AgentSession, exc: Exception) -> AgentSession:
    logger.error("agent session %s failed", row.id, exc_info=exc)
    row.status, row.error, row.finished_at = "failed", repr(exc)[:1000], datetime.now(UTC)
    await _save(engine, row)
    return row


async def _converse(
    engine: AsyncEngine,
    llm: ClaudeLLM,
    row: AgentSession,
    system: str,
    briefing: str,
    tools: Sequence[AgentTool],
    max_turns: int,
    usd_cap: float,
) -> None:
    by_name = {t.name: t for t in tools}
    messages: list[dict[str, Any]] = [{"role": "user", "content": briefing}]
    steps = _Steps(engine, row)
    warned = reminded = False
    while True:
        response = await llm.converse(messages, system=system, tools=[t.tool for t in tools])
        _count(row, llm)
        messages.append({"role": "assistant", "content": response.content})
        said = "\n".join(b.text for b in response.content if b.type == "text").strip()
        if said:
            await steps.add(None, None, said, False, 0)
        calls = [b for b in response.content if b.type == "tool_use"]
        if not calls:
            if reminded:  # asked once; its words are the summary
                row.status, row.summary = "done", said[:2000] or None
                return
            reminded = True
            messages.append({"role": "user", "content": NOT_FINISHED})
        else:
            results: list[dict[str, Any]] = []
            for call in calls:  # in order: a sale may pay for the buy after it
                output, failed = await _call(by_name, call, steps)
                results.append(
                    {
                        "type": "tool_result",
                        "tool_use_id": call.id,
                        "content": output,
                        "is_error": failed,
                    }
                )
            if any(c.name == FINISH for c in calls):
                row.status = "done"
                row.summary = next(
                    str(c.input.get("summary") or "") for c in calls if c.name == FINISH
                )[:2000]
                return
            near = row.cost_usd >= WARN_AT * usd_cap or row.turns >= max_turns - LAST_TURNS
            if near and not warned:
                warned = True
                results.append({"type": "text", "text": NEARLY_SPENT})
            messages.append({"role": "user", "content": results})
        if row.cost_usd >= usd_cap:
            row.status = "out_of_budget"
            return
        if row.turns >= max_turns:
            row.status = "out_of_turns"
            return


async def _call(by_name: dict[str, AgentTool], call: Any, steps: _Steps) -> tuple[str, bool]:
    started = time.monotonic()
    args = dict(call.input) if isinstance(call.input, dict) else {}
    failed = True
    tool = by_name.get(call.name)
    try:
        if tool is None:
            raise ToolError(f"there is no tool called {call.name}")
        output, failed = clip(await tool.run(args)), False
    except ToolError as exc:
        output = str(exc)
    except (KeyError, TypeError, ValueError) as exc:
        output = f"those arguments cannot be used: {exc!r}"
    except Exception as exc:  # one broken source must not end the session
        logger.exception("agent tool %s failed", call.name)
        output = f"the tool failed ({type(exc).__name__}); go on without it"
    await steps.add(call.name, args, output, failed, int(1000 * (time.monotonic() - started)))
    return output or "(nothing)", failed


def _count(row: AgentSession, llm: ClaudeLLM) -> None:
    used = llm.last_usage
    row.turns += 1
    row.input_tokens += used.input_tokens
    row.output_tokens += used.output_tokens
    row.cache_read_tokens += used.cache_read_tokens
    row.cache_write_tokens += used.cache_write_tokens
    row.cost_usd = round(row.cost_usd + float(used.cost_usd), 6)


class _Steps:
    def __init__(self, engine: AsyncEngine, row: AgentSession) -> None:
        assert row.id is not None
        self._engine, self._session_id, self._seq = engine, row.id, 0

    async def add(
        self,
        tool: str | None,
        args: dict[str, Any] | None,
        output: str,
        is_error: bool,
        elapsed_ms: int,
    ) -> None:
        self._seq += 1
        await _save(
            self._engine,
            AgentStep(
                session_id=self._session_id,
                seq=self._seq,
                at=datetime.now(UTC),
                tool=tool,
                args=args,
                output=output,
                is_error=is_error,
                elapsed_ms=elapsed_ms,
            ),
        )


async def _save(engine: AsyncEngine, row: Any) -> None:
    async with AsyncSession(engine, expire_on_commit=False) as session:
        session.add(row)
        await session.commit()
