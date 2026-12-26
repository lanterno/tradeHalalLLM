"""Tests for the prompt-block formatters in :mod:`trading.strategy`.

What the market did today and before is in ``test_tape_prompt.py``.
"""

from unittest.mock import MagicMock

from halal_trader.trading.strategy import _format_positions

# ── _format_positions ──────────────────────────────────────────


def test_format_positions_empty_returns_sentinel():
    assert _format_positions([]) == "No open positions."


def test_format_positions_renders_per_position_line():
    p = MagicMock(
        symbol="AAPL",
        qty=10,
        avg_entry_price=180.0,
        current_price=182.5,
        unrealized_pl=25.0,
        unrealized_plpc=0.0139,
    )
    out = _format_positions([p])
    assert "AAPL" in out
    assert "180.00" in out
    assert "182.50" in out
    assert "+$25.00" in out or "$+25.00" in out


def test_format_positions_negative_plpc_renders_minus_sign():
    """Sign is meaningful — the prompt uses it to nudge the LLM."""
    p = MagicMock(
        symbol="AAPL",
        qty=10,
        avg_entry_price=180.0,
        current_price=170.0,
        unrealized_pl=-100.0,
        unrealized_plpc=-0.0556,
    )
    out = _format_positions([p])
    assert "-$100.00" in out or "$-100.00" in out
    assert "-5" in out  # -5.56%
