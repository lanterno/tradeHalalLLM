"""The self-review writes observations and sets no limit (trading/self_improve.py)."""

from __future__ import annotations

from typing import Any
from unittest.mock import AsyncMock, MagicMock

from halal_trader.trading.self_improve import ReviewResult, StockTradeSelfReview

TRIP = {
    "symbol": "NVDA",
    "pnl": -5.0,
    "pnl_pct": -0.01,
    "buy_price": 100.0,
    "sell_price": 99.0,
    "duration_minutes": 30.0,
    "exit_reason": "stop_loss",
}


def _review(reply: dict[str, Any] | None = None) -> tuple[StockTradeSelfReview, Any, Any]:
    llm = MagicMock()
    llm.generate_json = AsyncMock(return_value=reply or {})
    adjustments = MagicMock(record_strategy_adjustment=AsyncMock())
    trades = MagicMock(get_completed_stock_round_trips=AsyncMock(return_value=[TRIP]))
    review = StockTradeSelfReview(llm=llm, strategy_adjustments=adjustments, trades=trades)
    return review, adjustments, trades


async def test_observations_are_stored_for_the_next_sessions():
    review, adjustments, trades = _review({"observations": ["buys at the open lost", " "]})
    result = await review.review()
    assert result.observations == ["buys at the open lost", " "]
    adjustments.record_strategy_adjustment.assert_awaited_once_with(
        parameter="self_review_observation.paper",
        old_value=None,
        new_value=0.0,
        reasoning="buys at the open lost",
    )
    trades.get_completed_stock_round_trips.assert_awaited_once_with(limit=100, lookback_days=1)


async def test_each_account_keeps_its_own_observations():
    """The live account read criticism of the paper one for weeks (until 2026-12)."""
    from halal_trader.trading.self_improve import observation_kind

    assert observation_kind("live") != observation_kind("paper")
    assert "self_review_observation" not in (observation_kind("live"), observation_kind("paper"))


async def test_a_limit_the_model_suggests_goes_nowhere():
    """It once told the next prompt a limit the order code did not enforce."""
    review, adjustments, _ = _review(
        {"parameter_adjustments": {"max_position_pct": 0.3, "daily_loss_limit": 0.05}}
    )
    await review.review()
    adjustments.record_strategy_adjustment.assert_not_awaited()
    assert review.format_adjustments_for_prompt() == ""
    for knob in ("max_position_pct", "daily_loss_limit"):
        assert knob not in review._SYSTEM_PROMPT


async def test_symbols_to_avoid_reach_the_prompt():
    review, _, _ = _review({"symbols_to_avoid": ["INTU"]})
    await review.review()
    assert "INTU" in review.format_adjustments_for_prompt()


def test_result_constructs_with_defaults():
    assert ReviewResult().observations == []
