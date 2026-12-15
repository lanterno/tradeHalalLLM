"""The Claude provider: what is sent, what a reply becomes, and who uses it."""

from __future__ import annotations

from datetime import UTC, datetime
from decimal import Decimal
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock

import pytest

from halal_trader.core.llm.claude import MAX_OUTPUT_TOKENS, ClaudeLLM
from halal_trader.core.llm.factory import create_classifier_llm, create_llm
from halal_trader.core.llm.glm import GLMLLM
from halal_trader.core.llm.quota import is_quota_error
from halal_trader.core.llm.tools import SUBMIT_DECISIONS_TOOL
from halal_trader.events.llm_score import GENERIC, post_cutoff, scorer_id

PLAN = {"decisions": [], "market_outlook": "flat"}


def _text(text: str) -> SimpleNamespace:
    return SimpleNamespace(type="text", text=text)


def _tool_use(name: str = "submit_decisions", args: Any = None) -> SimpleNamespace:
    return SimpleNamespace(type="tool_use", id="toolu_1", name=name, input=args or PLAN)


def _reply(*content: Any, stop_reason: str = "end_turn", **usage: int) -> SimpleNamespace:
    counts = {
        "input_tokens": 1000,
        "output_tokens": 100,
        "cache_read_input_tokens": 0,
        "cache_creation_input_tokens": None,
    } | usage
    return SimpleNamespace(
        # Thinking always comes first, with its text withheld.
        content=[SimpleNamespace(type="thinking", thinking=""), *content],
        stop_reason=stop_reason,
        stop_details=None,
        usage=SimpleNamespace(**counts),
    )


def _wired(reply: SimpleNamespace, model: str = "claude-opus-5-5") -> tuple[ClaudeLLM, AsyncMock]:
    llm = ClaudeLLM(model, "sk-ant-test")
    create = AsyncMock(return_value=reply)
    llm._client = SimpleNamespace(messages=SimpleNamespace(create=create))
    return llm, create


async def _decide(llm: ClaudeLLM) -> list[Any]:
    return await llm.generate_tool_call(
        "decide", tools=[SUBMIT_DECISIONS_TOOL], system="sys", force_tool="submit_decisions"
    )


# ── the request ───────────────────────────────────────────────


async def test_the_request_holds_nothing_the_api_refuses() -> None:
    """A forced tool, a temperature or a numeric bound in a strict schema is a 400."""
    llm, create = _wired(_reply(_tool_use(), stop_reason="tool_use"))
    await _decide(llm)
    sent = create.await_args.kwargs
    assert sent["tool_choice"]["type"] == "auto"
    assert not {"temperature", "top_p", "top_k", "thinking"} & set(sent)
    assert sent["max_tokens"] == MAX_OUTPUT_TOKENS
    assert sent["output_config"] == {"effort": "medium"}
    assert sent["system"] == "sys"
    [tool] = sent["tools"]
    assert tool["strict"] is True
    assert "minimum" not in str(tool) and "maximum" not in str(tool)
    # The bound is dropped from the copy sent, not from the tool.
    assert "minimum" in str(SUBMIT_DECISIONS_TOOL.input_schema)


async def test_the_prompt_names_the_tool_since_it_cannot_be_forced() -> None:
    llm, create = _wired(_reply(_tool_use()))
    await _decide(llm)
    prompt = create.await_args.kwargs["messages"][0]["content"]
    assert prompt.startswith("decide") and "`submit_decisions`" in prompt


# ── the reply ─────────────────────────────────────────────────


async def test_a_tool_call_comes_back_as_its_arguments() -> None:
    llm, _ = _wired(_reply(_tool_use(), stop_reason="tool_use"))
    [call] = await _decide(llm)
    assert (call.name, call.args, call.id) == ("submit_decisions", PLAN, "toolu_1")


async def test_an_answer_in_prose_is_a_failed_call_not_a_hold() -> None:
    llm, _ = _wired(_reply(_text("I would hold everything.")))
    with pytest.raises(ValueError, match="I would hold everything"):
        await _decide(llm)


@pytest.mark.parametrize("stop_reason", ["refusal", "max_tokens"])
async def test_a_declined_or_cut_reply_raises_but_is_still_paid_for(stop_reason: str) -> None:
    llm, _ = _wired(_reply(_tool_use(), stop_reason=stop_reason))
    with pytest.raises(ValueError, match=stop_reason):
        await _decide(llm)
    assert llm.last_usage.cost_usd > 0


async def test_json_is_asked_for_and_read_past_the_thinking_block() -> None:
    llm, create = _wired(_reply(_text('```json\n{"score": 0.7}\n```')))
    assert await llm.generate_json("h", system="score it") == {"score": 0.7}
    system = create.await_args.kwargs["system"]
    assert system.startswith("score it") and "JSON object" in system


async def test_cost_counts_cached_tokens_beside_the_input() -> None:
    llm, _ = _wired(
        _reply(_text("x"), cache_read_input_tokens=10_000, cache_creation_input_tokens=2_000)
    )
    await llm.generate("h")
    u = llm.last_usage
    assert (u.provider, u.input_tokens, u.cache_read_tokens) == ("claude", 1000, 10_000)
    # $4 in, $20 out, $0.20 cache read, $5 cache write, per million.
    assert u.cost_usd == Decimal("0.004") + Decimal("0.002") + Decimal("0.002") + Decimal("0.01")


@pytest.mark.parametrize(
    "message",
    [
        "Error code: 402 - {'type': 'error', 'error': {'type': 'billing_error'}}",
        "Your credit balance is too low to access the Anthropic API.",
        "Error code: 402 - This request requires more credits, or fewer max_tokens.",
    ],
)
def test_running_out_of_credit_is_recognised(message: str) -> None:
    assert is_quota_error(message)


# ── who uses it ───────────────────────────────────────────────


def _settings(model: str, classifier: str, *, claude_key: str = "sk-ant") -> Any:
    return SimpleNamespace(
        llm=SimpleNamespace(
            model=model,
            classifier_model=classifier,
            claude=SimpleNamespace(
                api_key=claude_key, effort="medium", classifier_effort="low", timeout_seconds=120
            ),
            glm=SimpleNamespace(
                api_key="sk-glm",
                base_url="https://openrouter.ai/api/v1",
                fallback_base_url="",
                fallback_model="",
                fallback_api_key="",
                timeout_seconds=60,
                thinking=False,
                require_parameters=True,
            ),
        )
    )


def test_each_role_gets_its_own_model_and_effort() -> None:
    s = _settings("claude-opus-5-5", "claude-haiku-5-5")
    strategy, classifier = create_llm(s), create_classifier_llm(s)
    assert isinstance(strategy, ClaudeLLM) and isinstance(classifier, ClaudeLLM)
    assert (strategy.model, strategy.effort) == ("claude-opus-5-5", "medium")
    assert (classifier.model, classifier.effort) == ("claude-haiku-5-5", "low")


def test_the_model_id_picks_the_provider_role_by_role() -> None:
    s = _settings("claude-opus-5-5", "z-ai/glm-5.2")
    assert isinstance(create_llm(s), ClaudeLLM)
    assert isinstance(create_classifier_llm(s), GLMLLM)


def test_no_key_stops_the_start() -> None:
    with pytest.raises(ValueError, match="ANTHROPIC_API_KEY"):
        create_llm(_settings("claude-opus-5-5", "claude-haiku-5-5", claude_key=""))


def test_a_model_scores_only_headlines_it_cannot_have_trained_on() -> None:
    assert post_cutoff("z-ai/glm-5.2") == datetime(2025, 12, 1, tzinfo=UTC)
    assert post_cutoff("claude-haiku-5-5") == datetime(2026, 12, 1, tzinfo=UTC)
    # `pending` reads the model back out of the scorer id.
    assert scorer_id("claude-haiku-5-5", GENERIC).split(":")[1] == "claude-haiku-5-5"
