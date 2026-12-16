"""Factory: the LLM for each role, its provider chosen by the model id.

A ``claude-`` id runs on the Claude API (``ANTHROPIC_API_KEY``). Any other id is
a GLM model on an OpenAI-compatible host (``GLM_API_KEY``), with an optional
second endpoint. So going back to GLM is two lines in ``.env``: ``LLM_MODEL``
and ``LLM_CLASSIFIER_MODEL``.
"""

from __future__ import annotations

import logging

from halal_trader.config import Settings, get_settings
from halal_trader.core.llm.base import BaseLLM
from halal_trader.core.llm.claude import ClaudeLLM, Effort, is_claude_model
from halal_trader.core.llm.fallback import FallbackLLM
from halal_trader.core.llm.glm import GLMLLM

logger = logging.getLogger(__name__)

# GLM classifier scores must be reproducible: the 2026-05-22 session logged
# the same headline scoring 0.70 on one call and 0.90 on the next, which
# makes the 0.85 entry threshold a coin-flip near the boundary. Pin the
# whole classifier stack to greedy decoding so a headline lands on one
# side of the threshold deterministically. (GLMLLM clamps 0.0 → 0.01 on
# Z.ai-style endpoints, which reject exactly 0.0.) Claude takes no temperature.
_CLASSIFIER_TEMPERATURE = 0.0


def _build_claude(settings: Settings, model: str, effort: Effort) -> BaseLLM:
    c = settings.llm.claude
    if not c.api_key:
        raise ValueError(
            f"ANTHROPIC_API_KEY is not set — the bot cannot start on {model} without it. "
            "Create a key at https://platform.claude.com/settings/keys "
            "and add ANTHROPIC_API_KEY=... to .env"
        )
    return ClaudeLLM(model, c.api_key, effort=effort, timeout_seconds=c.timeout_seconds)


def _build_glm_chain(
    settings: Settings,
    model: str,
    *,
    temperature: float = 0.2,
    thinking: bool | None = None,
) -> BaseLLM:
    """Primary GLM endpoint, plus a FallbackLLM wrap when a second endpoint is set.

    Both chain members are GLM-5.2 — the fallback is a different *host*
    for the same model (e.g. Z.ai direct behind OpenRouter), not a
    different model family. ``thinking=None`` inherits the configured
    default; the classifier pins it off.
    """
    g = settings.llm.glm
    if not g.api_key:
        raise ValueError(
            f"GLM_API_KEY is not set — the bot cannot start on {model} without it. "
            "Create a key at https://openrouter.ai/keys (default endpoint) "
            "and add GLM_API_KEY=... to .env"
        )
    think = g.thinking if thinking is None else thinking

    primary = GLMLLM(
        model=model,
        api_key=g.api_key,
        base_url=g.base_url,
        temperature=temperature,
        timeout_seconds=g.timeout_seconds,
        thinking=think,
        require_parameters=g.require_parameters,
    )

    if not (g.fallback_base_url or g.fallback_model):
        return primary

    fb_base = g.fallback_base_url or g.base_url
    fb_model = g.fallback_model or model
    if (fb_base.rstrip("/"), fb_model) == (g.base_url.rstrip("/"), model):
        logger.warning("GLM fallback endpoint is identical to the primary — skipping the chain")
        return primary

    fallback = GLMLLM(
        model=fb_model,
        api_key=g.fallback_api_key or g.api_key,
        base_url=fb_base,
        temperature=temperature,
        timeout_seconds=g.timeout_seconds,
        thinking=think,
        require_parameters=g.require_parameters,
    )
    logger.info(
        "GLM endpoint chain: %s (%s) -> %s (%s)",
        model,
        primary.base_url,
        fb_model,
        fallback.base_url,
    )
    return FallbackLLM(primary, [fallback])


def create_llm(settings: Settings | None = None) -> BaseLLM:
    """The strategy LLM (``LLM_MODEL``)."""
    if settings is None:
        settings = get_settings()
    model = settings.llm.model
    if is_claude_model(model):
        llm = _build_claude(settings, model, settings.llm.claude.effort)
    else:
        llm = _build_glm_chain(settings, model)
    logger.info("LLM: %s (%s)", model, llm.provider)
    return llm


def create_classifier_llm(settings: Settings | None = None) -> BaseLLM:
    """The LLM for the many small calls (``LLM_CLASSIFIER_MODEL``).

    Separate instances from the strategy LLM so backoff state and usage
    accounting don't bleed between the two workloads. It thinks as little as
    its provider allows: a 1-line headline needs fast, cheap classification,
    not strategy-tier reasoning.
    """
    if settings is None:
        settings = get_settings()
    model = settings.llm.classifier_model
    if is_claude_model(model):
        return _build_claude(settings, model, settings.llm.claude.classifier_effort)
    return _build_glm_chain(settings, model, temperature=_CLASSIFIER_TEMPERATURE, thinking=False)


def create_agent_llm(settings: Settings) -> ClaudeLLM:
    """The trading agent's model (``LLM_MODEL``): Claude only, since its loop
    replays Claude's own message blocks."""
    model, c = settings.llm.model, settings.llm.claude
    if not is_claude_model(model):
        raise ValueError(f"the agent runs on a claude- model, not {model}")
    if not c.api_key:
        raise ValueError("ANTHROPIC_API_KEY is not set: the agent cannot run without it")
    return ClaudeLLM(
        model,
        c.api_key,
        effort=settings.agent.effort,
        timeout_seconds=settings.agent.reply_timeout_seconds,
    )
