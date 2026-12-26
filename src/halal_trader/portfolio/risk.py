"""Portfolio-level risk engine — correlation, volatility-adjusted sizing, heat, drawdown."""

from __future__ import annotations

import logging
from collections.abc import Iterable
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from halal_trader.domain.models import Kline

logger = logging.getLogger(__name__)

_MIN_KLINES_FOR_CORRELATION = 30


@dataclass
class PortfolioRiskState:
    """Snapshot of portfolio-level risk metrics for a single cycle."""

    correlation_matrix: dict[str, dict[str, float]] = field(default_factory=dict)
    avg_correlation: float | None = None  # among what is held; None under two holdings
    adjusted_position_pcts: dict[str, float] = field(default_factory=dict)
    portfolio_heat: float = 0.0
    portfolio_heat_pct: float = 0.0
    drawdown_from_peak: float = 0.0
    drawdown_pct: float = 0.0
    is_halted: bool = False
    halt_reason: str = ""


class PortfolioRiskEngine:
    """Enforces portfolio-level risk constraints beyond individual SL/TP.

    - Correlation matrix: reduces exposure when positions are highly correlated
    - Volatility-adjusted sizing: scales position size inversely with ATR
    - Portfolio heat: blocks new entries when aggregate unrealized P&L is too negative
    - Drawdown circuit breaker: halts trading on deep peak-to-trough drawdown
    """

    def __init__(
        self,
        *,
        base_max_position_pct: float = 0.25,
        max_portfolio_heat_pct: float = 0.05,
        max_drawdown_pct: float = 0.08,
        high_correlation_threshold: float = 0.7,
        correlation_reduction_factor: float = 0.5,
        atr_baseline: float = 0.02,
    ) -> None:
        self._base_max_position_pct = base_max_position_pct
        self._max_heat_pct = max_portfolio_heat_pct
        self._max_drawdown_pct = max_drawdown_pct
        self._high_corr_threshold = high_correlation_threshold
        self._corr_reduction = correlation_reduction_factor
        self._atr_baseline = atr_baseline
        self._equity_peak: float = 0.0

    def seed_peak(self, equity: float) -> None:
        """Start from a peak reached before this engine was built."""
        self._equity_peak = max(self._equity_peak, equity)

    def evaluate(
        self,
        klines_by_symbol: dict[str, list[Kline]],
        indicators_cache: dict[str, dict[str, Any]],
        open_positions_value: dict[str, float],
        unrealized_pnl: dict[str, float],
        total_equity: float,
    ) -> PortfolioRiskState:
        """Run all risk checks and return the current risk state."""
        state = PortfolioRiskState()

        if total_equity > self._equity_peak:
            self._equity_peak = total_equity

        state.correlation_matrix = self._compute_correlations(klines_by_symbol)
        state.avg_correlation = self._average_correlation(
            state.correlation_matrix, open_positions_value
        )

        state.adjusted_position_pcts = self._compute_adjusted_sizing(
            indicators_cache, state.correlation_matrix, list(open_positions_value.keys())
        )

        total_unrealized = sum(unrealized_pnl.values())
        state.portfolio_heat = total_unrealized
        state.portfolio_heat_pct = total_unrealized / total_equity if total_equity > 0 else 0

        if self._equity_peak > 0:
            state.drawdown_from_peak = self._equity_peak - total_equity
            state.drawdown_pct = state.drawdown_from_peak / self._equity_peak
        else:
            state.drawdown_from_peak = 0.0
            state.drawdown_pct = 0.0

        if state.drawdown_pct >= self._max_drawdown_pct:
            state.is_halted = True
            state.halt_reason = (
                f"Drawdown circuit breaker: {state.drawdown_pct:.1%} "
                f"exceeds {self._max_drawdown_pct:.1%} limit"
            )
            logger.warning(state.halt_reason)

        if state.portfolio_heat_pct < -self._max_heat_pct:
            state.is_halted = True
            state.halt_reason = (
                f"Portfolio heat limit: unrealized P&L {state.portfolio_heat_pct:.1%} "
                f"exceeds -{self._max_heat_pct:.1%} threshold"
            )
            logger.warning(state.halt_reason)

        return state

    def _compute_correlations(
        self, klines_by_symbol: dict[str, list[Kline]]
    ) -> dict[str, dict[str, float]]:
        """Compute pairwise Pearson correlation of returns."""
        symbols = sorted(klines_by_symbol.keys())
        if len(symbols) < 2:
            return {}

        returns_by_sym: dict[str, np.ndarray] = {}
        for sym in symbols:
            klines = klines_by_symbol[sym]
            if len(klines) < _MIN_KLINES_FOR_CORRELATION:
                continue
            closes = np.array([k.close for k in klines])
            returns = np.diff(closes) / closes[:-1]
            returns_by_sym[sym] = returns

        valid_symbols = sorted(returns_by_sym.keys())
        if len(valid_symbols) < 2:
            return {}

        min_len = min(len(r) for r in returns_by_sym.values())
        matrix: dict[str, dict[str, float]] = {}

        for i, sym_a in enumerate(valid_symbols):
            matrix[sym_a] = {}
            for j, sym_b in enumerate(valid_symbols):
                if i == j:
                    matrix[sym_a][sym_b] = 1.0
                elif j < i:
                    matrix[sym_a][sym_b] = matrix[sym_b][sym_a]
                else:
                    r_a = returns_by_sym[sym_a][-min_len:]
                    r_b = returns_by_sym[sym_b][-min_len:]
                    corr = float(np.corrcoef(r_a, r_b)[0, 1])
                    matrix[sym_a][sym_b] = corr if np.isfinite(corr) else 0.0

        return matrix

    def _average_correlation(
        self, corr_matrix: dict[str, dict[str, float]], held: Iterable[str]
    ) -> float | None:
        """Average pairwise correlation of what is held; None when no two holdings
        have one. (It was the average of the whole list, said of the portfolio.)"""
        symbols = [s for s in held if s in corr_matrix]
        values = [corr_matrix[a][b] for i, a in enumerate(symbols) for b in symbols[i + 1 :]]
        return float(np.mean(values)) if values else None

    def _adaptive_corr_threshold(self, indicators_cache: dict[str, dict[str, Any]]) -> float:
        """Tighten the correlation cutoff when realised vol runs hot.

        Static thresholds (the legacy 0.7) over-restrict during calm
        regimes (where 0.6 correlations are nearly meaningless because
        every pair is doing nothing) and under-restrict during stress
        regimes (where 0.6 is "everything moves together — please don't
        stack risk"). We anchor to ``_atr_baseline``: when the universe-
        median ATR runs ≥ 1.5× baseline, drop the threshold by 0.1; when
        it's ≤ 0.7× baseline, raise it by 0.1. Bounded to keep the knob
        sane (never below 0.4 — too noisy — never above 0.9 — too loose).
        """
        if not indicators_cache or self._atr_baseline <= 0:
            return self._high_corr_threshold

        atrs = [ind.get("atr_pct", 0) for ind in indicators_cache.values() if not ind.get("error")]
        atrs = [float(a) for a in atrs if a and a > 0]
        if not atrs:
            return self._high_corr_threshold

        median_atr = float(np.median(atrs))
        ratio = median_atr / self._atr_baseline
        if ratio >= 1.5:
            adjusted = self._high_corr_threshold - 0.10
        elif ratio <= 0.7:
            adjusted = self._high_corr_threshold + 0.10
        else:
            adjusted = self._high_corr_threshold
        return max(0.4, min(0.9, adjusted))

    def _compute_adjusted_sizing(
        self,
        indicators_cache: dict[str, dict[str, Any]],
        corr_matrix: dict[str, dict[str, float]],
        open_symbols: list[str],
    ) -> dict[str, float]:
        """Compute risk-adjusted position size for each symbol."""
        result: dict[str, float] = {}

        corr_threshold = self._adaptive_corr_threshold(indicators_cache)

        for symbol, indicators in indicators_cache.items():
            if indicators.get("error"):
                result[symbol] = self._base_max_position_pct
                continue

            pct = self._base_max_position_pct

            raw_atr = indicators.get("atr_pct", 0)
            atr_pct = float(raw_atr) if raw_atr is not None else 0.0
            if atr_pct > 0 and self._atr_baseline > 0:
                vol_scale = min(2.0, max(0.3, self._atr_baseline / atr_pct))
                pct *= vol_scale

            if corr_matrix and open_symbols:
                max_corr_with_open = 0.0
                for open_sym in open_symbols:
                    if open_sym in corr_matrix and symbol in corr_matrix.get(open_sym, {}):
                        c = abs(corr_matrix[open_sym][symbol])
                        max_corr_with_open = max(max_corr_with_open, c)

                if max_corr_with_open >= corr_threshold:
                    pct *= self._corr_reduction

            result[symbol] = max(0.05, min(pct, self._base_max_position_pct))

        return result

    def format_for_prompt(self, state: PortfolioRiskState) -> str:
        """Format the risk state as text for the LLM prompt."""
        lines = []

        if state.avg_correlation is not None:
            corr_label = (
                "HIGH"
                if state.avg_correlation > 0.7
                else ("MODERATE" if state.avg_correlation > 0.4 else "LOW")
            )
            lines.append(
                f"Average correlation of your holdings (daily moves, two months): "
                f"{state.avg_correlation:.2f} ({corr_label})"
            )

        if state.portfolio_heat != 0:
            lines.append(
                f"Portfolio Heat: ${state.portfolio_heat:+,.2f} "
                f"({state.portfolio_heat_pct:+.1%} of equity)"
            )

        if state.drawdown_pct > 0:
            lines.append(
                f"Drawdown from Peak: {state.drawdown_pct:.1%} "
                f"(max allowed: {self._max_drawdown_pct:.1%})"
            )

        if state.adjusted_position_pcts:
            adjusted = []
            for sym, pct in sorted(state.adjusted_position_pcts.items()):
                if abs(pct - self._base_max_position_pct) > 0.01:
                    adjusted.append(f"{sym} {pct:.0%}")
            if adjusted:
                lines.append(
                    f"Suggested largest position, as a share of the portfolio (smaller for a "
                    f"name whose usual daily range is wide or that moves with one you hold; "
                    f"advice, the code enforces only {self._base_max_position_pct:.0%}): "
                    + ", ".join(adjusted)
                    + f". Names not listed: {self._base_max_position_pct:.0%}, or not known."
                )

        if state.is_halted:
            lines.append(f"⚠ RISK HALT: {state.halt_reason}")

        if not lines:
            if not state.adjusted_position_pcts:
                return ""  # no bars were read: nothing is known, which is not "nothing to flag"
            return (
                f"Nothing to flag: {self._base_max_position_pct:.0%} is the largest position "
                "for every name."
            )
        return "\n".join(lines)
