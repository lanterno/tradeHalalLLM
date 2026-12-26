"""Tests for the pure helpers in :mod:`trading.edgar_catalysts`.

The full source's HTTP path is covered in `test_edgar_catalysts.py`.
This file pins the pure helper underneath, `_summarize_items`.
"""

from __future__ import annotations

from halal_trader.trading.edgar_catalysts import _summarize_items

# ── _summarize_items ────────────────────────────────────────


def test_empty_list_returns_empty_string():
    assert _summarize_items([]) == ""


def test_known_item_resolves_to_human_label():
    out = _summarize_items(["2.02"])
    # The known label for 2.02 is "results of operations (earnings)".
    assert "earnings" in out


def test_item_prefix_stripped_before_lookup():
    """EDGAR sometimes returns "Item 2.02" rather than the bare key."""
    out = _summarize_items(["Item 2.02"])
    assert "earnings" in out


def test_unknown_item_falls_back_to_raw_number():
    """If we don't have a label for an item, render the cleaned number
    verbatim — better than dropping the signal entirely."""
    out = _summarize_items(["9.99"])
    assert "9.99" in out


def test_truncates_after_three_items_to_keep_prompt_cheap():
    """Filings can list many items; only the first 3 are summarised."""
    items = ["2.02", "5.02", "1.01", "8.01", "7.01"]
    out = _summarize_items(items)
    # First three labels present.
    assert "earnings" in out  # 2.02
    assert "executive departure" in out  # 5.02
    assert "material agreement entered" in out  # 1.01
    # Fourth + onward dropped.
    assert "other events" not in out  # 8.01


def test_separator_is_semicolon_space():
    """Stable separator so the prompt template can split / count."""
    out = _summarize_items(["2.02", "5.02"])
    assert "; " in out
    parts = out.split("; ")
    assert len(parts) == 2
