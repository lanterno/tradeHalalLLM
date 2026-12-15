"""LLM abstraction — Claude, with GLM-5.2 kept as the way back.

Public surface re-exports the same names that lived in the old
``halal_trader.core.llm`` module so callers don't need to change.
"""

from halal_trader.core.llm.base import BaseLLM, _clean_json_body, strip_thinking
from halal_trader.core.llm.claude import ClaudeLLM
from halal_trader.core.llm.factory import create_classifier_llm, create_llm
from halal_trader.core.llm.fallback import FallbackLLM
from halal_trader.core.llm.glm import GLMLLM

__all__ = [
    "BaseLLM",
    "ClaudeLLM",
    "GLMLLM",
    "FallbackLLM",
    "create_llm",
    "create_classifier_llm",
    "strip_thinking",
    "_clean_json_body",
]
