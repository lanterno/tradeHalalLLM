"""The day trader's review of its own closed trades.

An LLM reads the closed round trips and the orders that failed, and writes
observations. They are stored and shown to the next sessions' prompts.

**It sets no limit.** Until 2026-12-16 it could also move ``max_position_pct``
and ``daily_loss_limit``, but only in the prompt: the order code and the loss
limit kept enforcing the configured values, so the model was told one limit
and held to another (it moved its daily loss limit between 0.5% and 5% within
half an hour on 10-16 and 10-21). Limits belong to the operator (HAL-14).
"""

from __future__ import annotations

import logging
import time as _time
from collections import Counter
from dataclasses import dataclass, field
from typing import Any, ClassVar

from halal_trader.core import events
from halal_trader.db.repos import StrategyAdjustmentRepo, TradeRepo
from halal_trader.domain.ports import LLMBackend
from halal_trader.portfolio.core_account import configured_day_trader

logger = logging.getLogger(__name__)

OBSERVATION_DAYS = 10  # trading days an observation is shown for


def observation_kind(account: str) -> str:
    """The ``strategy_adjustments.parameter`` of one account's observations.

    The table has no account column, so the name carries it. Rows named plainly
    ``self_review_observation`` are older (until 2026-12): they are of the paper
    account, by an earlier model, and were shown to the live one for weeks.
    """
    return f"self_review_observation.{account}"


_STOCK_SYSTEM_PROMPT = """\
You are reviewing your own stock trading decisions. Your goal is to identify patterns \
in the losing trades that would help the next decisions.

Analyze the trades below. Each trade includes:
- The exit price, P&L, and exit reason
- Hold duration

Focus on:
1. What patterns appear in the losing trades? (e.g., trading against the trend, exit timing)
2. Are there symbols that consistently lose money?

A few trades prove little: say how many trades support each observation. Position and \
loss limits are set by the operator and are not yours to change or to comment on.

You MUST respond with valid JSON:
{
  "observations": ["<pattern 1>", "<pattern 2>", ...],
  "symbols_to_avoid": ["<symbol1>", ...],
  "strategy_notes": "<overall strategy recommendation>"
}
"""


@dataclass
class ReviewResult:
    """Result of a self-review session."""

    observations: list[str] = field(default_factory=list)
    symbols_to_avoid: list[str] = field(default_factory=list)
    strategy_notes: str = ""


class StockTradeSelfReview:
    """Reviews closed Alpaca round trips and failed orders into observations."""

    _SYSTEM_PROMPT: ClassVar[str] = _STOCK_SYSTEM_PROMPT

    _REVIEW_COOLDOWN_SECONDS: ClassVar[int] = 300
    """Min interval between consecutive reviews."""

    # ── Lifecycle ────────────────────────────────────────────────

    def __init__(
        self,
        llm: LLMBackend,
        *,
        strategy_adjustments: StrategyAdjustmentRepo,
        trades: TradeRepo,
        consecutive_loss_trigger: int = 3,
        exec_failure_trigger: int = 10,
    ) -> None:
        self._llm = llm
        self._trades = trades
        self._strategy_adjustments = strategy_adjustments
        self._consecutive_loss_trigger = consecutive_loss_trigger
        self._exec_failure_trigger = exec_failure_trigger
        self._symbols_to_avoid: list[str] = []
        self._exec_failures: dict[str, list[str]] = {}
        self._last_review_time: float = 0

    @property
    def symbols_to_avoid(self) -> list[str]:
        return self._symbols_to_avoid.copy()

    def format_adjustments_for_prompt(self) -> str:
        """What the review asks of the next decisions, for the trading prompt."""
        lines = []
        if self._symbols_to_avoid:
            lines.append(f"- Avoid these symbols: {', '.join(self._symbols_to_avoid)}")
        return "\n".join(lines) if lines else ""

    # ── Exec-failure tracking ────────────────────────────────────

    def record_execution_failure(self, symbol: str, error_type: str) -> None:
        """Track an execution failure for a symbol."""
        failures = self._exec_failures.setdefault(symbol, [])
        failures.append(error_type)
        if len(failures) > 50:
            self._exec_failures[symbol] = failures[-50:]

    def _get_failure_summary(self) -> str:
        """Summarize execution failures for the review prompt."""
        if not self._exec_failures:
            return ""
        lines = ["=== EXECUTION FAILURES ==="]
        for symbol, errors in sorted(self._exec_failures.items()):
            counts = Counter(errors)
            summary = ", ".join(f"{err}: {cnt}" for err, cnt in counts.most_common(5))
            lines.append(f"  {symbol}: {len(errors)} failures ({summary})")
        return "\n".join(lines)

    # ── Trigger logic ────────────────────────────────────────────

    async def should_trigger_review(self) -> bool:
        """Check if conditions warrant a review (losses or repeated failures)."""
        now = _time.monotonic()
        if now - self._last_review_time < self._REVIEW_COOLDOWN_SECONDS:
            return False

        total_exec_failures = sum(len(v) for v in self._exec_failures.values())
        if total_exec_failures >= self._exec_failure_trigger:
            return True

        round_trips = await self._fetch_round_trips(
            limit=self._consecutive_loss_trigger, lookback_days=None
        )
        if len(round_trips) < self._consecutive_loss_trigger:
            return False

        recent = round_trips[: self._consecutive_loss_trigger]
        return all(rt["pnl"] < 0 for rt in recent)

    # ── Review orchestration ─────────────────────────────────────

    async def review(self, lookback_days: int = 1) -> ReviewResult:
        """Run a self-review session on recent trades."""
        self._last_review_time = _time.monotonic()

        round_trips = await self._fetch_round_trips(limit=100, lookback_days=lookback_days)
        failure_summary = self._get_failure_summary()

        if not round_trips and not failure_summary:
            logger.info("No trades to review")
            return ReviewResult()

        if round_trips:
            trades_text = self._format_trades_for_review(round_trips)
        else:
            trades_text = "No completed trades."

        prompt = f"""\
=== TRADES TO REVIEW ({len(round_trips)} trades from last {lookback_days} day(s)) ===

{trades_text}

{failure_summary}

=== SUMMARY ===
Total trades: {len(round_trips)}
Winners: {sum(1 for rt in round_trips if rt["pnl"] > 0)}
Losers: {sum(1 for rt in round_trips if rt["pnl"] <= 0)}
Total P&L: ${sum(rt["pnl"] for rt in round_trips):+,.2f}

Analyze these trades and execution failures, and suggest improvements.
"""

        try:
            raw = await self._llm.generate_json(prompt, system=self._SYSTEM_PROMPT)
            result = self._parse_review(raw)

            # Persist observations so they survive into tomorrow's
            # session prompt, as StrategyAdjustment rows named for this
            # account; the cycle reads only those (observation_kind).
            kind = observation_kind(configured_day_trader())
            for obs in result.observations:
                obs_text = (obs or "").strip()
                if not obs_text:
                    continue
                try:
                    await self._strategy_adjustments.record_strategy_adjustment(
                        parameter=kind,
                        old_value=None,
                        new_value=0.0,
                        reasoning=obs_text[:500],
                    )
                except Exception as exc:  # noqa: BLE001
                    logger.debug("Failed to persist observation: %r", exc)

            self._avoid(result.symbols_to_avoid)
            self._exec_failures.clear()

            logger.info(
                "Self-review complete (stock): %d observations, %d symbols to avoid",
                len(result.observations),
                len(result.symbols_to_avoid),
            )

            return result

        except Exception as e:  # noqa: BLE001 — logged; the next review retries
            # Mirror the strategy's insufficient_quota handling: this
            # error is non-transient, every retry burns another API
            # call. Push the next-eligible review out by 1 hour
            # (instead of the normal cooldown) so the operator gets
            # one log per hour, not one per 5 minutes.
            err_text = str(e)
            if "insufficient_quota" in err_text or "exceeded your current quota" in err_text:
                self._last_review_time = _time.monotonic() + 3600 - self._REVIEW_COOLDOWN_SECONDS
                logger.critical(
                    "Self-review LLM out of credits — review backed off 1h",
                    extra={"event": events.LLM_INSUFFICIENT_QUOTA},
                )
            else:
                logger.error("Self-review failed: %r", e)
            return ReviewResult()

    # ── Helpers ──────────────────────────────────────────────────

    def _format_trades_for_review(self, round_trips: list[dict[str, Any]]) -> str:
        """Format trades with context for the review prompt.

        Reads ``rt["symbol"]``, as ``get_completed_stock_round_trips`` returns it.
        """
        lines = []
        for i, rt in enumerate(round_trips, 1):
            pnl_label = "WIN" if rt["pnl"] > 0 else "LOSS"
            dur = rt["duration_minutes"]
            dur_str = f"{dur:.0f}m" if dur < 60 else f"{dur / 60:.1f}h"

            lines.append(
                f"Trade #{i} [{pnl_label}]: {rt['symbol']} | "
                f"Entry: ${rt['buy_price']:,.2f} → Exit: ${rt['sell_price']:,.2f} | "
                f"P&L: ${rt['pnl']:+,.2f} ({rt['pnl_pct']:+.2%}) | "
                f"Duration: {dur_str} | Reason: {rt.get('exit_reason', 'unknown')}"
            )

        return "\n".join(lines)

    def _parse_review(self, raw: dict[str, Any]) -> ReviewResult:
        """Parse the LLM review response into a ReviewResult."""
        return ReviewResult(
            observations=raw.get("observations", []),
            symbols_to_avoid=raw.get("symbols_to_avoid", []),
            strategy_notes=raw.get("strategy_notes", ""),
        )

    def _avoid(self, symbols: list[str]) -> None:
        if symbols:
            self._symbols_to_avoid = list(set(self._symbols_to_avoid) | set(symbols))
            logger.info("Symbols to avoid updated: %s", self._symbols_to_avoid)

    async def _fetch_round_trips(
        self, *, limit: int, lookback_days: int | None
    ) -> list[dict[str, Any]]:
        """Closed round-trips, newest first, in the canonical dict shape
        (``symbol``, ``buy_price``, ``sell_price``, ``pnl``, ``pnl_pct``,
        ``duration_minutes``, ``exit_reason``)."""
        return await self._trades.get_completed_stock_round_trips(
            limit=limit, lookback_days=lookback_days
        )


__all__ = ["OBSERVATION_DAYS", "StockTradeSelfReview", "observation_kind"]
