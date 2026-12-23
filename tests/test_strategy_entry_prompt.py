"""The day-trader's prompt does not push it to trade.

Pinned after the pre-registered test of its old setup (quant_trials 31,
research/intraday_entry.py): buying intraday momentum trailed SPY to the
close on 2016-2024, and any entry without a reason loses its round trip.
"""

from __future__ import annotations

from halal_trader.trading.strategy import SYSTEM_PROMPT, WHOLE_SHARES

PROMPT = SYSTEM_PROMPT.format(
    max_position_pct=0.2,
    daily_loss_limit=0.02,
    max_positions=5,
    quantity_rule=WHOLE_SHARES[0],
    quantity_type=WHOLE_SHARES[1],
)


def test_the_prompt_sets_no_entry_quota() -> None:
    for pressure in (
        "1-4 entries",
        "1–4 setups",
        "zero-trade day is not",
        "sitting on cash all day is a failure",
        "Aim for 2–4 open positions",
    ):
        assert pressure not in PROMPT


def test_the_prompt_does_not_name_momentum_as_a_setup() -> None:
    assert "intraday momentum (>0.5%" not in PROMPT
    assert "Being up today is not by itself a reason to buy" in PROMPT


def test_an_empty_plan_is_a_valid_answer() -> None:
    assert "An empty decisions list is the right answer" in PROMPT
    assert "Cash is a position" in PROMPT


def test_news_informs_a_trade_and_never_gates_one() -> None:
    """From 17 October to 23 December 2026 the prompt made fresh news the only setup;
    the operator had meant it as one input (2026-12-23)."""
    assert "News is ONE input among the others" in PROMPT
    assert "the absence of news NEVER rules out a buy or a sell" in PROMPT
    assert "the setup this strategy is built on" not in PROMPT
    assert "the catalyst is the reason" not in PROMPT
