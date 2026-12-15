"""Shared credit/quota-exhaustion detection for LLM call errors.

One source of truth for the substrings that mean "the account is out of
money/credits" — a non-transient failure where retries burn API calls
without any chance of success. Matched case-insensitively on the error
message because the SDK exception class isn't always preserved through
the wrapper layers (FallbackLLM, asyncio.wait_for, broad excepts).

Markers cover the OpenAI-compat shape (``insufficient_quota`` /
"exceeded your current quota"), OpenRouter's two 402s ("Insufficient
credits"; "This request requires more credits, or fewer max_tokens", which
went unrecognised from 2026-11-06 while every call failed), and Claude's
(``billing_error``, "credit balance is too low").
"""

from __future__ import annotations

QUOTA_ERROR_MARKERS: tuple[str, ...] = (
    "insufficient_quota",
    "exceeded your current quota",
    "insufficient credits",
    "requires more credits",
    "billing_error",
    "credit balance is too low",
)


def is_quota_error(error: Exception | str) -> bool:
    """True when *error* indicates credit/quota exhaustion (non-transient)."""
    msg = str(error).lower()
    return any(marker in msg for marker in QUOTA_ERROR_MARKERS)
