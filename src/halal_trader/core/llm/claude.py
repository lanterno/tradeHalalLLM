"""Claude through Anthropic's own API (the operator's key), the default provider.

What differs from the OpenAI-compatible GLM client (glm.py), and why:

* **No forced tool call.** Claude Opus 5.5 and Sonnet 5.5 refuse
  ``tool_choice`` ``tool``/``any`` with a 400. ``force_tool`` becomes an
  instruction to call that tool, under ``tool_choice: auto``. ``auto`` does
  not guarantee a call, so a reply without one raises: the strategy records a
  FAILED decision, never a quiet HOLD.
* **Strict tools.** The API holds the arguments to the schema. It does not
  accept numeric bounds there, so ``Tool.for_anthropic`` drops them; the
  strategy's own validation still applies them.
* **No temperature.** The API version this SDK speaks refuses it. Scores can
  therefore differ a little between two calls on the same headline.
* **No JSON mode.** ``generate_json`` asks for a bare JSON object instead, and
  an unparseable reply raises, as before.
* **Thinking cannot be turned off** on every model; ``effort`` sets its depth.
  It is billed as output and counts toward ``max_tokens``.
"""

from __future__ import annotations

import asyncio
import logging
import time
from typing import Any, Literal

from halal_trader.core import events
from halal_trader.core.llm import spend
from halal_trader.core.llm.base import BaseLLM, CallUsage
from halal_trader.core.llm.pricing import compute_cost_usd
from halal_trader.core.llm.tools import Tool, ToolCall

logger = logging.getLogger(__name__)

Effort = Literal["low", "medium", "high"]

# Thinking included. Below the size the SDK insists on streaming for.
MAX_OUTPUT_TOKENS = 16_000

_JSON_ONLY = (
    "Reply with one JSON object and nothing else: no prose before or after it, no code fence."
)


def is_claude_model(model: str) -> bool:
    return model.startswith("claude-")


class ClaudeLLM(BaseLLM):
    """One Claude model over the Messages API."""

    provider = "claude"
    supports_tool_use = True

    def __init__(
        self,
        model: str,
        api_key: str,
        *,
        effort: Effort = "medium",
        timeout_seconds: int = 120,
    ) -> None:
        super().__init__(model)
        self.api_key = api_key
        self.effort: Effort = effort
        self.timeout_seconds = timeout_seconds
        self._client: Any = None

    def _get_client(self) -> Any:
        if self._client is None:
            from anthropic import AsyncAnthropic

            self._client = AsyncAnthropic(api_key=self.api_key, timeout=self.timeout_seconds)
        return self._client

    async def _create(self, prompt: str, system: str | None, **kwargs: Any) -> Any:
        return await self._send([{"role": "user", "content": prompt}], system, **kwargs)

    async def converse(
        self, messages: list[dict[str, Any]], *, system: str, tools: list[Tool]
    ) -> Any:
        """The next reply in a conversation with tools (agent/loop.py keeps it).

        The caller appends ``response.content`` unchanged, thinking blocks
        included, and never edits an earlier message: Claude checks that a
        thinking block is replayed in the conversation that made it. The
        prefix is cached, so each turn pays a twentieth for what came before.
        """
        return await self._send(
            messages,
            system,
            tools=[t.for_anthropic() for t in tools],
            tool_choice={"type": "auto"},
            cache_control={"type": "ephemeral"},
        )

    async def _send(self, messages: list[dict[str, Any]], system: str | None, **kwargs: Any) -> Any:
        """One metered request. Raises when the reply was declined or cut short."""
        await spend.before_call()  # BudgetExhausted once an enforced cap is spent
        if system:
            kwargs["system"] = system
        t0 = time.monotonic()
        # The outer timeout bounds the SDK's own retries too.
        response = await asyncio.wait_for(
            self._get_client().messages.create(
                model=self.model,
                max_tokens=MAX_OUTPUT_TOKENS,
                messages=messages,
                output_config={"effort": self.effort},
                **kwargs,
            ),
            timeout=self.timeout_seconds,
        )
        usage = self._usage_from_response(response, time.monotonic() - t0)
        await spend.after_call(usage.cost_usd)  # a declined or cut reply is billed too
        if response.stop_reason in ("refusal", "max_tokens"):
            details = getattr(response, "stop_details", None)
            category = getattr(details, "category", None)
            raise ValueError(
                f"Claude reply unusable: stop_reason={response.stop_reason}"
                + (f" ({category})" if category else "")
            )
        return response

    def _usage_from_response(self, response: Any, elapsed: float) -> CallUsage:
        u = response.usage
        usage = CallUsage(
            provider=self.provider,
            model=self.model,
            # Cached tokens are reported beside input_tokens, not inside them.
            input_tokens=u.input_tokens or 0,
            output_tokens=u.output_tokens or 0,
            cache_read_tokens=u.cache_read_input_tokens or 0,
            cache_write_tokens=u.cache_creation_input_tokens or 0,
            elapsed_ms=int(elapsed * 1000),
        )
        usage.cost_usd = compute_cost_usd(
            self.model,
            input_tokens=usage.input_tokens,
            output_tokens=usage.output_tokens,
            cache_read_tokens=usage.cache_read_tokens,
            cache_write_tokens=usage.cache_write_tokens,
        )
        self._record_usage(usage)
        logger.info(
            "claude call complete in %.1fs (tokens=%d, cost=$%.4f)",
            elapsed,
            usage.total_tokens,
            usage.cost_usd,
            extra={
                "event": events.LLM_CALL_COMPLETE,
                "provider": self.provider,
                "model": self.model,
                "elapsed_ms": usage.elapsed_ms,
                "input_tokens": usage.input_tokens,
                "output_tokens": usage.output_tokens,
                "cache_read_tokens": usage.cache_read_tokens,
                "cache_write_tokens": usage.cache_write_tokens,
                "cost_usd": float(usage.cost_usd),
            },
        )
        return usage

    async def generate(self, prompt: str, system: str | None = None) -> str:
        response = await self._create(prompt, system)
        return "".join(b.text for b in response.content if b.type == "text")

    async def generate_json(self, prompt: str, system: str | None = None) -> dict[str, Any]:
        return await super().generate_json(
            prompt, system=f"{system}\n\n{_JSON_ONLY}" if system else _JSON_ONLY
        )

    async def generate_tool_call(
        self,
        prompt: str,
        *,
        tools: list[Any],
        system: str | None = None,
        force_tool: str | None = None,
    ) -> list[Any]:
        if force_tool:
            # Last, so it settles any "respond with JSON" wording in the prompt.
            prompt = (
                f"{prompt}\n\nGive your answer by calling the `{force_tool}` tool exactly once. "
                "Do not write the answer as text."
            )
        response = await self._create(
            prompt,
            system,
            tools=[t.for_anthropic() for t in tools],
            tool_choice={"type": "auto", "disable_parallel_tool_use": True},
        )
        calls = [
            ToolCall(name=b.name, args=dict(b.input), id=b.id)
            for b in response.content
            if b.type == "tool_use"
        ]
        if force_tool and not any(c.name == force_tool for c in calls):
            said = "".join(b.text for b in response.content if b.type == "text")
            raise ValueError(f"Claude did not call {force_tool!r}; it wrote: {said[:500]!r}")
        return calls
